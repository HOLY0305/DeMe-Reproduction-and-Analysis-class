#!/usr/bin/env python3
"""Recompute P16 fixed RNG hashes and verify the locked gate and asset evidence."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

ROOT = Path("/raid/huanghonglin/workspace/Generative")
P16 = ROOT / "deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118"
DATA = P16 / "验收/data"
RUN_GATE = P16 / "runs/gate"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
TEST = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_test"
STUDENT = P11 / "runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin"
BASE = P10 / "assets/ema_converted_base/diffusion_pytorch_model.bin"
EXPECTED_TEACHERS = (
    "80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5",
    "ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d",
    "5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e",
    "2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5",
)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_tensor(value: torch.Tensor) -> str:
    raw = value.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    gate_path = RUN_GATE / "gate_decision.json"
    diagnostic_path = RUN_GATE / "gate_diagnostic.json"
    decision = read_json(gate_path)
    diagnostic = read_json(diagnostic_path)
    asset = read_json(DATA / "asset_registry.json")
    sidecar_hash = (RUN_GATE / "gate_decision.sha256").read_text().split()[0]
    assert sha_file(gate_path) == sidecar_hash
    assert sha_file(DATA / "gate_decision.json") == sidecar_hash
    assert sha_file(DATA / "gate_diagnostic.json") == sha_file(diagnostic_path)
    assert decision["diagnostic_sha256"] == sha_file(diagnostic_path)
    assert decision["decision"] == "FAIL" and not decision["training_authorized_by_gate"]

    index_gen = torch.Generator(device="cpu").manual_seed(20261118)
    indices = torch.randperm(10_000, generator=index_gen)[:512]
    timestep_gen = torch.Generator(device="cpu").manual_seed(20261119)
    clean_t = torch.cat(
        [torch.randint(low, high, (128,), generator=timestep_gen, dtype=torch.long)
         for low, high in ((0, 250), (250, 500), (500, 750), (750, 1000))]
    )
    noise_gen = torch.Generator(device="cpu").manual_seed(20261120)
    noise = torch.randn((1024, 3, 32, 32), generator=noise_gen, dtype=torch.float32)
    assert indices.tolist() == diagnostic["dataset"]["indices"]
    assert clean_t.tolist() == diagnostic["sampling"]["timesteps_by_selected_image"]
    assert sha_tensor(indices) == diagnostic["dataset"]["indices_sha256_tensor_bytes"]
    assert sha_tensor(clean_t) == diagnostic["sampling"]["timestep_sha256_tensor_bytes"]
    assert sha_tensor(noise) == diagnostic["sampling"]["noise_tensor_sha256"]
    assert len(set(indices.tolist())) == 512
    assert len(diagnostic["sampling"]["sample_timesteps"]) == 1024
    assert len(diagnostic["sampling"]["sample_image_indices"]) == 1024

    selected_records = diagnostic["dataset"]["selected_image_records"]
    assert len(selected_records) == 512
    for row, image_index in zip(selected_records, indices.tolist()):
        assert row["index"] == image_index
        image_path = TEST / row["filename"]
        assert sha_file(image_path) == row["sha256"]

    bin_checks = []
    active = []
    for index, (low, high) in enumerate(((0, 250), (250, 500), (500, 750), (750, 1000))):
        summary = diagnostic["bins"][index]
        rows = summary["sample_rows"]
        assert summary["noise_samples"] == len(rows) == 256
        assert summary["unique_images"] == len({row["image_index"] for row in rows}) == 128
        assert all(low <= row["timestep"] < high for row in rows)
        for image_index in {row["image_index"] for row in rows}:
            repeated = [row for row in rows if row["image_index"] == image_index]
            assert len(repeated) == 2
            assert sorted(row["noise_repeat"] for row in repeated) == [0, 1]
            assert repeated[0]["timestep"] == repeated[1]["timestep"]
        student_mse = math.fsum(row["student_epsilon_mse"] for row in rows) / len(rows)
        teacher_mse = math.fsum(row["expert_epsilon_mse"] for row in rows) / len(rows)
        disagreement = math.fsum(row["student_expert_disagreement_mse"] for row in rows) / len(rows)
        gain = (student_mse - teacher_mse) / student_mse
        assert math.isclose(student_mse, summary["student_epsilon_mse"], rel_tol=0, abs_tol=1e-12)
        assert math.isclose(teacher_mse, summary["expert_epsilon_mse"], rel_tol=0, abs_tol=1e-12)
        assert math.isclose(disagreement, summary["student_expert_disagreement_mse"], rel_tol=0, abs_tol=1e-12)
        assert math.isclose(gain, summary["relative_gain"], rel_tol=0, abs_tol=1e-12)
        computed_active = gain >= 0.01 and disagreement > 1e-10
        assert computed_active == summary["active"] == decision["bins"][index]["active"]
        assert summary["all_metrics_finite"]
        assert summary["teacher_state_digest_before_sha256"] == summary["teacher_state_digest_after_sha256"]
        if computed_active:
            active.append(index)
        bin_checks.append({"bin": f"B{index}", "samples": len(rows), "metrics_recomputed": True, "active": computed_active})
    assert active == decision["active_bins"] == [3]
    assert len(active) < decision["thresholds"]["minimum_active_bins"]

    assert sha_file(STUDENT) == asset["student"]["sha256"] == "49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2"
    assert sha_file(BASE) == asset["base"]["sha256"] == "7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9"
    assert asset["student"]["loaded_state_matches_p11_registry"]
    assert asset["student"]["forward_audit"]["independent_reload_forward_elementwise_equal"]
    for index, teacher in enumerate(asset["teachers"]):
        checkpoint = Path(teacher["checkpoint"]["path"])
        status = Path(teacher["status_path"]).read_text(encoding="utf-8")
        assert sha_file(checkpoint) == teacher["checkpoint"]["sha256"] == EXPECTED_TEACHERS[index]
        assert status.startswith("COMPLETE updates=20000 ")
        assert teacher["state_dict_load"] == "strict=True"
        assert teacher["forward_audit"]["state_unchanged"]
        assert teacher["forward_audit"]["output_finite"]

    training = read_json(DATA / "train_summary.json")
    fid = read_json(DATA / "fid_results.json")
    assert training["formal_optimizer_updates_total"] == 0
    assert training["A"]["completed_updates"] == training["B"]["completed_updates"] == 0
    assert fid["p16_fid_runs_completed"] == 0 and fid["A"]["fid"] is None and fid["B"]["fid"] is None
    run_files = [str(path.relative_to(P16 / "runs")) for path in (P16 / "runs").rglob("*") if path.is_file()]
    assert all(path.startswith("gate/") for path in run_files)

    report = {
        "status": "passed",
        "gate_decision_sha256": sidecar_hash,
        "diagnostic_sha256": sha_file(diagnostic_path),
        "asset_registry_sha256": sha_file(DATA / "asset_registry.json"),
        "fixed_rng_reproduction": {"indices": True, "timesteps": True, "noise": True},
        "selected_images_sha_verified": 512,
        "bin_checks": bin_checks,
        "active_bins": active,
        "gate_fail_reason": "active bin count 1 is below the preregistered minimum 2",
        "teacher_identity_and_strict_load_checks": 4,
        "formal_training_updates": 0,
        "p16_fid_runs": 0,
        "runs_tree_contains_only_gate_evidence": True,
    }
    (DATA / "evidence_integrity_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
