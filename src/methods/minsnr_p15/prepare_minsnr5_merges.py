#!/usr/bin/env python3
"""Merge the four fixed Min-SNR-5 experts at Equal and global scale 0.5."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
P15 = ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
EMA_BASE = P10 / "assets/ema_converted_base"
RUN = P15 / "runs/minsnr5_full_finetune"
MERGE_ROOT = P15 / "runs/merge_models"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
EVAL_HELPER = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED))

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def state_digest(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(json.dumps(list(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()

spec = importlib.util.spec_from_file_location("p15_eval_helpers", EVAL_HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
helper.RUN_ROOT = P15 / "runs"
helper.EVAL_ROOT = MERGE_ROOT
helper.MODEL_DIR = EMA_BASE
checkpoints = []
for branch in range(4):
    root = RUN / f"branch_{branch:02d}"
    status = root / "status.txt"
    ckpt = root / "output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
    if not status.is_file() or not status.read_text().startswith("COMPLETE updates=20000 "):
        raise RuntimeError(f"Min-SNR branch {branch} is incomplete: {status}")
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    checkpoints.append(ckpt)

base_model = helper.DDIMPipeline.from_pretrained(str(EMA_BASE)).unet
base_model.add_adapters()
base_state = base_model.state_dict()
base_sq = 0.0
for key, value in base_state.items():
    if value.dtype not in (torch.int64, torch.uint8):
        base_sq += float(value.double().square().sum().item())
base_norm = base_sq ** 0.5
task_vector_norms = []
for index, path in enumerate(checkpoints):
    state = torch.load(path, map_location="cpu")
    if isinstance(state, torch.nn.Module):
        state = state.state_dict()
    if set(state) != set(base_state):
        raise RuntimeError(f"branch {index} state keys differ from the base")
    sq = 0.0
    for key, base_value in base_state.items():
        value = state[key]
        if value.shape != base_value.shape or value.dtype != base_value.dtype:
            raise RuntimeError(f"branch {index} state mismatch at {key}")
        if base_value.dtype not in (torch.int64, torch.uint8):
            sq += float((value.double() - base_value.double()).square().sum().item())
    norm = sq ** 0.5
    task_vector_norms.append({"branch": index, "l2_norm": norm, "relative_to_base": norm / base_norm})
    del state

registry = {}
for name, weights in [
    ("1.0", (0.25, 0.25, 0.25, 0.25)),
    ("0.5", (0.125, 0.125, 0.125, 0.125)),
]:
    out_dir = MERGE_ROOT / f"minsnr5_scale_{name.replace('.', 'p')}"
    merged = helper.merge_candidate(weights, checkpoints, out_dir)
    formula_error = helper.validate_final_merge(weights, checkpoints, merged)
    model = torch.load(merged, map_location="cpu")
    registry[name] = {
        "weights": list(weights),
        "weights_sum": float(sum(weights)),
        "model_checkpoint": str(merged.resolve()),
        "model_sha256": sha(merged),
        "merged_state_sha256": state_digest(model),
        "merge_formula_max_abs_error": formula_error,
        "base_sha256": sha(EMA_BASE / "diffusion_pytorch_model.bin"),
        "branch_checkpoint_sha256": [sha(path) for path in checkpoints],
    }
    del model
if registry["1.0"]["merge_formula_max_abs_error"] > 1e-6 or registry["0.5"]["merge_formula_max_abs_error"] > 1e-6:
    raise RuntimeError("Task Vector merge formula audit failed")
out = {
    "method": "Min-SNR-5-DeMe",
    "base_model": str(EMA_BASE.resolve()),
    "base_checkpoint_sha256": sha(EMA_BASE / "diffusion_pytorch_model.bin"),
    "branch_checkpoints": [str(x.resolve()) for x in checkpoints],
    "branch_checkpoint_sha256": [sha(x) for x in checkpoints],
    "base_state_l2_norm": base_norm,
    "task_vector_norms": task_vector_norms,
    "merges": registry,
    "merge_code_sha256": sha(FIXED / "merge.py"),
    "task_vector_code_sha256": sha(FIXED / "task_vectors.py"),
}
MERGE_ROOT.mkdir(parents=True, exist_ok=True)
(P15 / "runs/minsnr5_merge_registry.json").write_text(json.dumps(out, indent=2) + "\n")
(P15 / "runs/merge_models/merge_registry.json").write_text(json.dumps({"ema": registry}, indent=2) + "\n")
print(json.dumps(out, indent=2))
