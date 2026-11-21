#!/usr/bin/env python3
"""CPU-only norms and pairwise cosine diagnostics for the four DeMe experts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
RUNS = P11 / "runs"
P10_RUN = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline"
OLD_FULL = ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028"
MERGES = RUNS / "merge_models"
torch.set_num_threads(4)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu")
    return obj.state_dict() if isinstance(obj, torch.nn.Module) else obj


def branch_paths(base_id: str) -> list[Path]:
    root = P10_RUN if base_id == "ema" else OLD_FULL
    out = []
    for i in range(4):
        p = root / f"branch_{i:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        status = root / f"branch_{i:02d}/status.txt"
        if not status.is_file() or not status.read_text().startswith("COMPLETE updates=20000 "):
            raise RuntimeError(f"Missing completed branch {base_id}:{i}")
        out.append(p)
    return out


def classify(key: str) -> str:
    if key.startswith("down_blocks."):
        return "down"
    if key.startswith("mid_block."):
        return "mid"
    if key.startswith("up_blocks."):
        return "up"
    if key.startswith("adapter_list."):
        index = int(key.split(".")[1])
        if index <= 3:
            return "down"
        if index == 4:
            return "mid"
        return "up"
    return "other"


def analyze_base(base_id: str, base_path: Path) -> dict:
    branch_files = branch_paths(base_id)
    base = state(base_path)
    branches = [state(p) for p in branch_files]
    expected_keys = set(base)
    if any(set(x) != expected_keys for x in branches):
        raise RuntimeError(f"{base_id}: base/branch state key sets differ")
    groups = ["global", "down", "mid", "up", "other"]
    norm2 = {g: [0.0] * 4 for g in groups}
    base_norm2 = {g: 0.0 for g in groups}
    dot = {g: [[0.0] * 4 for _ in range(4)] for g in groups}
    mean_norm2 = {g: 0.0 for g in groups}
    tensor_counts = {g: 0 for g in groups}
    element_counts = {g: 0 for g in groups}
    dtype_counts: dict[str, int] = {}
    for key in sorted(expected_keys):
        ref = base[key]
        if ref.shape != branches[0][key].shape or any(
            ref.shape != branch[key].shape or ref.dtype != branch[key].dtype for branch in branches
        ):
            raise RuntimeError(f"shape/dtype mismatch: {key}")
        if not ref.is_floating_point():
            continue
        group = classify(key)
        memberships = ("global", group) if group != "global" else ("global",)
        bv = ref.to(torch.float64)
        deltas = [(branch[key].to(torch.float64) - bv) for branch in branches]
        mean_delta = sum(deltas) / 4.0
        for g in memberships:
            tensor_counts[g] += 1
            element_counts[g] += ref.numel()
            base_norm2[g] += float(torch.sum(bv * bv).item())
            mean_norm2[g] += float(torch.sum(mean_delta * mean_delta).item())
            for i in range(4):
                norm2[g][i] += float(torch.sum(deltas[i] * deltas[i]).item())
                for j in range(i, 4):
                    value = float(torch.sum(deltas[i] * deltas[j]).item())
                    dot[g][i][j] += value
                    if i != j:
                        dot[g][j][i] += value
        dtype_counts[str(ref.dtype)] = dtype_counts.get(str(ref.dtype), 0) + 1
        del bv, deltas, mean_delta

    result: dict = {
        "base_id": base_id,
        "base_state_sha256": sha256(base_path),
        "branch_checkpoint_sha256": [sha256(p) for p in branch_files],
        "branch_checkpoint_paths": [str(p) for p in branch_files],
        "task_vector_definition": "tau_i = theta_i - theta_base",
        "adapter_projection_group_mapping": "adapter_list.0-3 down, .4 mid, .5-8 up",
        "dtype_tensor_counts": dtype_counts,
        "groups": {},
    }
    for group in groups:
        norms = [norm2[group][i] ** 0.5 for i in range(4)]
        base_norm = base_norm2[group] ** 0.5
        cosine = []
        for i in range(4):
            row = []
            for j in range(4):
                denominator = (norm2[group][i] * norm2[group][j]) ** 0.5
                row.append(dot[group][i][j] / denominator if denominator else None)
            cosine.append(row)
        mean_norm = mean_norm2[group] ** 0.5
        result["groups"][group] = {
            "floating_tensor_count": tensor_counts[group],
            "floating_parameter_elements": element_counts[group],
            "base_l2_norm": base_norm,
            "task_vector_l2_norms": norms,
            "task_vector_relative_to_base": [n / base_norm if base_norm else None for n in norms],
            "pairwise_cosine": cosine,
            "mean_task_vector_l2_norm": mean_norm,
            "mean_task_vector_relative_to_base": mean_norm / base_norm if base_norm else None,
            "merge_delta_l2_norms": {str(s): s * mean_norm for s in (0.5, 0.75, 1.0)},
            "merge_delta_relative_to_base": {str(s): s * mean_norm / base_norm if base_norm else None for s in (0.5, 0.75, 1.0)},
        }
    return result


def main() -> None:
    registry = json.loads((MERGES / "merge_registry.json").read_text())
    ema_base_path = Path(registry["ema"]["0.0"]["model_checkpoint"])
    nonema_base_path = Path(registry["nonema_zero_for_C1"]["model_checkpoint"])
    result = {
        "task": "P11 Task Vector magnitude and pairwise direction diagnostics",
        "script_sha256": sha256(Path(__file__).resolve()),
        "torch_version": torch.__version__,
        "no_gpu_used": True,
        "ema": analyze_base("ema", ema_base_path),
        "nonema": analyze_base("nonema", nonema_base_path),
        "interpretation_limit": "Task Vector cosine is an accumulated parameter displacement relation, not an instantaneous gradient-conflict measure.",
    }
    output = RUNS / "task_vector_diagnostics.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)
    print(json.dumps({
        k: {
            g: {"norms": v["task_vector_l2_norms"],
                "relative": v["task_vector_relative_to_base"],
                "mean_relative": v["mean_task_vector_relative_to_base"],
                "cosine": v["pairwise_cosine"]}
            for g, v in result[k]["groups"].items()
        }
        for k in ("ema", "nonema")
    }, indent=2))


if __name__ == "__main__":
    main()
