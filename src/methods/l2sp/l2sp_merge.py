#!/usr/bin/env python3
"""Merge the four completed P13 EMA experts at the two preregistered scales."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
P13 = ROOT / "deliverables/DEME_L2SP_TRAINING_P13_20261111"
P13_RUN = P13 / "runs/formal_l2sp_baseline"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
EMA_BASE = P10 / "assets/ema_converted_base"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
HELPER = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py"
MERGE_ROOT = P13 / "runs/merged_models"
REGISTRY = MERGE_ROOT / "merge_registry.json"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED))

from diffusers import DDPMPipeline


def import_helper(path: Path):
    spec = importlib.util.spec_from_file_location("p13_merge_eval_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import fixed DeMe merge helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ev = import_helper(HELPER)
ev.MODEL_DIR = EMA_BASE
ev.RUN_ROOT = P13_RUN
ev.EVAL_ROOT = MERGE_ROOT


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state_of(path: Path):
    value = torch.load(str(path), map_location="cpu")
    return value.state_dict() if isinstance(value, torch.nn.Module) else value


def state_sha(state) -> str:
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tensor.dtype).encode("ascii"))
        h.update(json.dumps(list(tensor.shape)).encode("ascii"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def completed_branch_checkpoints() -> list[Path]:
    checkpoints = []
    for index in range(4):
        branch = P13_RUN / f"branch_{index:02d}"
        status = branch / "status.txt"
        path = branch / "output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        if not status.is_file() or not status.read_text().startswith("COMPLETE updates=20000 "):
            raise RuntimeError(f"P13 branch {index} has not completed 20,000 updates")
        if not path.is_file():
            raise FileNotFoundError(path)
        checkpoints.append(path)
    return checkpoints


def task_vector_norms(base_state, checkpoints: list[Path], param_names: set[str]) -> list[dict]:
    base_sq = torch.zeros((), dtype=torch.float64)
    for name in param_names:
        base_sq += base_state[name].double().square().sum()
    base_norm = float(base_sq.sqrt())
    rows = []
    p10_checkpoints = [
        P10_RUN / f"branch_{i:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        for i in range(4)
    ]
    for index, p13_path in enumerate(checkpoints):
        p13_state = state_of(p13_path)
        p10_state = state_of(p10_checkpoints[index])
        if set(p13_state) != set(base_state) or set(p10_state) != set(base_state):
            raise RuntimeError(f"State keys mismatch for branch {index}")
        sq_p13 = torch.zeros((), dtype=torch.float64)
        sq_p10 = torch.zeros((), dtype=torch.float64)
        for name in param_names:
            if p13_state[name].shape != base_state[name].shape or p10_state[name].shape != base_state[name].shape:
                raise RuntimeError(f"Task Vector tensor shape mismatch: {name}")
            sq_p13 += (p13_state[name].double() - base_state[name].double()).square().sum()
            sq_p10 += (p10_state[name].double() - base_state[name].double()).square().sum()
        norm_p13 = float(sq_p13.sqrt())
        norm_p10 = float(sq_p10.sqrt())
        rows.append({
            "branch": index,
            "p13_task_vector_l2": norm_p13,
            "p13_relative_to_base_parameter_l2": norm_p13 / base_norm,
            "p10_task_vector_l2": norm_p10,
            "p10_relative_to_base_parameter_l2": norm_p10 / base_norm,
            "p13_to_p10_task_vector_norm_ratio": norm_p13 / norm_p10 if norm_p10 else None,
        })
    return rows


def main() -> None:
    MERGE_ROOT.mkdir(parents=True, exist_ok=True)
    checkpoint_paths = completed_branch_checkpoints()
    checkpoint_hashes = [file_sha(p) for p in checkpoint_paths]
    base_path = EMA_BASE / "diffusion_pytorch_model.bin"
    base_hash = file_sha(base_path)

    if REGISTRY.is_file():
        old = json.loads(REGISTRY.read_text())
        if old.get("base_sha256") != base_hash or old.get("branch_checkpoint_sha256") != checkpoint_hashes:
            raise RuntimeError("Existing P13 merge registry belongs to different assets; refusing overwrite")

    base_pipe = DDPMPipeline.from_pretrained(str(EMA_BASE), local_files_only=True)
    base_pipe.unet.add_adapters()
    base_state = base_pipe.unet.state_dict()
    param_names = {name for name, _ in base_pipe.unet.named_parameters()}
    if len(param_names) != 337 or sum(base_state[name].numel() for name in param_names) != 36_237_827:
        raise RuntimeError("Unexpected P10 EMA+Projection parameter scope")

    l2sp_diagnostics = task_vector_norms(base_state, checkpoint_paths, param_names)
    candidates = {
        "equal": (0.25, 0.25, 0.25, 0.25),
        "scale_0p5": (0.125, 0.125, 0.125, 0.125),
    }
    output = {
        "status": "completed",
        "base_model": str(base_path.resolve()),
        "base_sha256": base_hash,
        "anchor_lambda": 1e-6,
        "branch_checkpoint_paths": [str(p.resolve()) for p in checkpoint_paths],
        "branch_checkpoint_sha256": checkpoint_hashes,
        "task_vector_base": "P10 VainF EMA base plus identity-initialized 9-layer Projection state",
        "task_vector_parameter_scope": "337 trainable Student tensors; 36,237,827 parameters",
        "branch_task_vector_norms": l2sp_diagnostics,
        "merge_candidates": {},
    }
    for name, weights in candidates.items():
        model_dir = MERGE_ROOT / name
        merged_path = ev.merge_candidate(weights, checkpoint_paths, model_dir)
        formula_error = ev.validate_final_merge(weights, checkpoint_paths, merged_path)
        output["merge_candidates"][name] = {
            "weights": list(weights),
            "weights_sum": sum(weights),
            "model_checkpoint": str(merged_path.resolve()),
            "model_sha256": file_sha(merged_path),
            "merged_state_sha256": state_sha(state_of(merged_path)),
            "merge_formula_max_abs_error": formula_error,
        }
    if any(v["merge_formula_max_abs_error"] > 1e-6 for v in output["merge_candidates"].values()):
        raise RuntimeError("P13 merged model failed the fixed Task Vector formula check")
    REGISTRY.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
