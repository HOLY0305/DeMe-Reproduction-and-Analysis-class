#!/usr/bin/env python3
"""Check four-way full-state DeMe merging using the existing full-finetune smoke checkpoint."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
ALIGNMENT_DIR = ROOT / "deliverables" / "DEME_REPRO_ALIGNMENT_20261028"
EXPERIMENT_DIR = ROOT / "deliverables" / "DEME_REAL_EXPERIMENT_20261022"
FIXED_SOURCE = ROOT / "deliverables" / "P06_20261020_01" / "source" / "patched"
ENV_PYTHON = ROOT / "P06_20261020_01" / "env" / "bin" / "python"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
CHECKPOINT = (
    ALIGNMENT_DIR
    / "runs/full_finetune_smoke/branch_00_fp32/checkpoint-3/unet_ema_lora/diffusion_pytorch_model.bin"
)
OUTPUT_DIR = ALIGNMENT_DIR / "runs/full_finetune_smoke/four_vector_merge_validation"
EVALUATOR = EXPERIMENT_DIR / "runs/formal_baseline_20261022/evaluate_and_merge.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not ENV_PYTHON.is_file() or not CHECKPOINT.is_file() or not EVALUATOR.is_file():
        raise FileNotFoundError("Pinned Python environment, full checkpoint, or formal evaluator is missing")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite merge validation output: {OUTPUT_DIR}")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DIFFUSERS_OFFLINE"] = "1"
    os.environ["PYTHONPATH"] = str(FIXED_SOURCE) + os.pathsep + os.environ.get("PYTHONPATH", "")
    sys.path.insert(0, str(FIXED_SOURCE))

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly the explicitly authorized CUDA device")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected CUDA device: {torch.cuda.get_device_name(0)}")
    free_mib = int(
        subprocess.check_output(
            ["nvidia-smi", "-i", GPU_UUID, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    )
    if free_mib < 4000:
        raise RuntimeError(f"Authorized GPU has only {free_mib} MiB free; no training or other process was touched")

    spec = importlib.util.spec_from_file_location("deme_formal_evaluator", EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load formal evaluator: {EVALUATOR}")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    checkpoints = [CHECKPOINT] * 4
    weights = (0.25, 0.25, 0.25, 0.25)
    merged_path = evaluator.merge_candidate(weights, checkpoints, OUTPUT_DIR / "merge")
    merge_formula_max_abs_error = evaluator.validate_final_merge(weights, checkpoints, merged_path)

    state = torch.load(str(CHECKPOINT), map_location="cpu")
    projection_shapes = [
        list(state[f"adapter_list.{index}.weight"].shape)
        for index in range(9)
    ]
    if any(f"adapter_list.{index}.weight" not in state for index in range(9)):
        raise RuntimeError("Expected all nine CIFAR channel-wise projection tensors in the full checkpoint")

    result = {
        "status": "completed",
        "validation_scope": "four TaskVectors built from the same existing full-finetune smoke checkpoint; verifies evaluator loading and 4-way merge algebra, not distinct branch training",
        "gpu_uuid": GPU_UUID,
        "gpu_name": torch.cuda.get_device_name(0),
        "free_memory_mib_before": free_mib,
        "source_checkpoint": str(CHECKPOINT),
        "source_checkpoint_sha256": sha256(CHECKPOINT),
        "task_vector_count": len(checkpoints),
        "merge_weights": list(weights),
        "projection_shapes": projection_shapes,
        "merged_checkpoint": str(merged_path),
        "merged_checkpoint_sha256": sha256(merged_path),
        "merge_formula_max_abs_error": merge_formula_max_abs_error,
        "sampling_performed": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
