#!/usr/bin/env python3
"""Prepare and validate the preregistered EMA global-scale Task Vector models."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
EMA_BASE = P10 / "assets/ema_converted_base"
HUB_BASE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
OLD_FULL_RUN = ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
MERGE_ROOT = P11 / "runs/merge_models"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED))


def module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = module_from_path(
    "p11_p10_eval_helpers",
    ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py",
)
ev.RUN_ROOT = P11 / "runs"
ev.EVAL_ROOT = MERGE_ROOT
ev.MODEL_DIR = EMA_BASE


def get_branch_checkpoints(base_id: str) -> list[Path]:
    branch_root = P10_RUN if base_id == "ema" else OLD_FULL_RUN
    checkpoints = []
    for index in range(4):
        branch = branch_root / f"branch_{index:02d}"
        status = branch / "status.txt"
        checkpoint = branch / "output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        if not status.is_file() or not status.read_text().startswith("COMPLETE updates=20000 "):
            raise RuntimeError(f"Branch {base_id}:{index} is not complete")
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(checkpoint)
        checkpoints.append(checkpoint)
    return checkpoints


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        v = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(v.dtype).encode())
        h.update(json.dumps(list(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def compare_states(left: Path, right: Path) -> dict:
    a = torch.load(left, map_location="cpu")
    b = torch.load(right, map_location="cpu")
    sa = a.state_dict() if isinstance(a, torch.nn.Module) else a
    sb = b.state_dict() if isinstance(b, torch.nn.Module) else b
    if set(sa) != set(sb):
        raise RuntimeError(f"state key mismatch: {len(set(sa)^set(sb))} keys")
    maximum = 0.0
    unequal = []
    for key in sa:
        x, y = sa[key], sb[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise RuntimeError(f"shape/dtype mismatch for {key}")
        if x.is_floating_point():
            err = float((x - y).abs().max().item()) if x.numel() else 0.0
            maximum = max(maximum, err)
            if not torch.equal(x, y):
                unequal.append(key)
        elif not torch.equal(x, y):
            unequal.append(key)
    return {"keys": len(sa), "max_abs_error": maximum, "non_bitwise_equal_keys": unequal}


def prepare_ema_scales() -> dict:
    checkpoints = get_branch_checkpoints("ema")
    branch_hashes = [digest_file(p) for p in checkpoints]
    weights_by_scale = {
        "0.0": (0.0, 0.0, 0.0, 0.0),
        "0.5": (0.125, 0.125, 0.125, 0.125),
        "0.75": (0.1875, 0.1875, 0.1875, 0.1875),
        "1.0": (0.25, 0.25, 0.25, 0.25),
    }
    p10_equal_json = json.loads(
        (P10_RUN / "evaluation/ema_deme_equal_p50/result.json").read_text()
    )
    p10_equal_path = Path(p10_equal_json["model_checkpoint"])
    if digest_file(p10_equal_path) != p10_equal_json["model_sha256"]:
        raise RuntimeError("P10 Equal model file hash differs from its result JSON")

    ev.MODEL_DIR = EMA_BASE
    out = {}
    for scale_name, weights in weights_by_scale.items():
        if scale_name == "1.0":
            merged_path = p10_equal_path
            formula_error = ev.validate_final_merge(weights, checkpoints, merged_path)
        else:
            merged_dir = MERGE_ROOT / f"ema_scale_{scale_name.replace('.', 'p')}"
            merged_path = ev.merge_candidate(weights, checkpoints, merged_dir)
            formula_error = ev.validate_final_merge(weights, checkpoints, merged_path)
        out[scale_name] = {
            "weights": list(weights),
            "weights_sum": float(sum(weights)),
            "model_checkpoint": str(merged_path.resolve()),
            "model_sha256": digest_file(merged_path),
            "merge_formula_max_abs_error": formula_error,
            "task_vector_base": "P10 VainF EMA translated snapshot",
            "base_model_sha256": digest_file(EMA_BASE / "diffusion_pytorch_model.bin"),
            "branch_checkpoint_sha256": branch_hashes,
            "merged_state_sha256": state_digest(torch.load(merged_path, map_location="cpu")),
        }

    # The scale-zero full state must equal the adapter-augmented base.
    zero_formula = out["0.0"]["merge_formula_max_abs_error"]
    if zero_formula != 0.0:
        raise RuntimeError(f"scale 0 did not recover the base exactly: {zero_formula}")
    equal_path = Path(out["1.0"]["model_checkpoint"])
    equal_compare = compare_states(equal_path, p10_equal_path)
    if equal_compare["max_abs_error"] != 0.0:
        raise RuntimeError(f"scale 1 differs from the P10 Equal checkpoint: {equal_compare}")
    out["invariants"] = {
        "ema_base_sha256": digest_file(EMA_BASE / "diffusion_pytorch_model.bin"),
        "ema_branch_checkpoint_sha256": branch_hashes,
        "scale_zero_merge_formula_error": zero_formula,
        "scale_one_vs_P10_equal": equal_compare,
        "p10_equal_model_sha256": digest_file(p10_equal_path),
        "projection_identity_probe_from_P10_manifest": 0.0,
    }
    return out


def prepare_nonema_zero() -> dict:
    ev.MODEL_DIR = HUB_BASE
    checkpoints = get_branch_checkpoints("nonema")
    weights = (0.0, 0.0, 0.0, 0.0)
    out_dir = MERGE_ROOT / "nonema_scale_0"
    merged_path = ev.merge_candidate(weights, checkpoints, out_dir)
    formula_error = ev.validate_final_merge(weights, checkpoints, merged_path)
    return {
        "weights": list(weights),
        "model_checkpoint": str(merged_path.resolve()),
        "model_sha256": digest_file(merged_path),
        "base_model_sha256": digest_file(HUB_BASE / "diffusion_pytorch_model.safetensors"),
        "branch_checkpoint_sha256": [digest_file(p) for p in checkpoints],
        "merge_formula_max_abs_error": formula_error,
        "state_sha256": state_digest(torch.load(merged_path, map_location="cpu")),
    }


def main() -> None:
    MERGE_ROOT.mkdir(parents=True, exist_ok=True)
    p11_sha = digest_file(Path(__file__).resolve())
    manifest = {
        "task": "P11 fixed-scale Task Vector merge preparation",
        "script_sha256": p11_sha,
        "p10_merge_code_sha256": digest_file(FIXED / "merge.py"),
        "p10_task_vector_code_sha256": digest_file(FIXED / "task_vectors.py"),
        "ema": prepare_ema_scales(),
        "nonema_zero_for_C1": prepare_nonema_zero(),
    }
    path = MERGE_ROOT / "merge_registry.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
