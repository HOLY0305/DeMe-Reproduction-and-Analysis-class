#!/usr/bin/env python3
"""Read-only helpers for the preregistered DeMe-P18 diagnostics."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/raid/huanghonglin/workspace/Generative")
OUT = ROOT / "deliverables/DEME_P17_DEGRADATION_DIAG_P18_20261119"
P17 = ROOT / "deliverables/DEME_POSTMERGE_KD_AB_P17_20261118"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
EXPERIMENT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022"
PATCHED = ROOT / "deliverables/P06_20261020_01/source/patched"
P17_SCRIPTS = P17 / "scripts"
sys.path.insert(0, str(P17_SCRIPTS))
import p17_common as c  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

GPU_UUID = c.GPU_UUID
BASE = P10 / "assets/ema_converted_base"
STUDENT = P11 / "runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin"
A = P17 / "runs/training/A_control/checkpoint-2000/diffusion_pytorch_model.bin"
B = P17 / "runs/training/B_expertKD/checkpoint-2000/diffusion_pytorch_model.bin"
MODEL_PATHS = {"P11": STUDENT, "A": A, "B": B}
EXPECTED_MODEL_SHA = {
    "P11": "49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2",
    "A": "cfe4d1ee330fc090bf5f8fc655f0afcbb5b8b556e346443ebada51072b7ad2be",
    "B": "c6446f6ba2b3e2d53bb3ddaf52cecdd6a8da3a9afc358afd91a5abdf3c9a76da",
}
EXPECTED_BASE_SHA = "7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9"
P10_EXPERT_SHA = list(c.BRANCH_SHA256)
EXPECTED_EVENT_AGGREGATE = "423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743"
P11_RESULT = P11 / "runs/evaluations/scale_s0p5_P50_confirm50000_seed20261024/result.json"
P17_FID = {
    "A": P17 / "runs/evaluation/A_P50/fid_result_p17.json",
    "B": P17 / "runs/evaluation/B_P50/fid_result_p17.json",
}
P17_TRAIN = {"A": P17 / "runs/training/A_control", "B": P17 / "runs/training/B_expertKD"}
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
TEST_DIR = EXPERIMENT / "assets/cifar10/cifar10_imagefolder_test"
TRAIN_DIR = EXPERIMENT / "assets/cifar10/cifar10_imagefolder_train"
REFERENCE = EXPERIMENT / "runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_record(path: Path, expected: str | None = None) -> dict:
    digest = sha256_file(path)
    return {
        "path": str(path.resolve()),
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "expected_sha256": expected,
        "matches_expected": expected is None or digest == expected,
    }


def authorized_gpu_status() -> dict:
    import subprocess

    line = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID,
         "--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {
        "uuid": line[0].strip(), "name": line[1].strip(),
        "memory_used_mib": int(line[2]), "memory_free_mib": int(line[3]),
        "utilization_percent": int(line[4]),
    }


def require_authorized_gpu(min_free_mib: int = 4000) -> dict:
    status = authorized_gpu_status()
    if status["uuid"] != GPU_UUID or status["name"] != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected GPU identity: {status}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Only the preregistered authorized GPU must be visible")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected visible device: {torch.cuda.get_device_name(0)}")
    if status["memory_free_mib"] < min_free_mib:
        raise RuntimeError(f"Authorized GPU free memory {status['memory_free_mib']}MiB < {min_free_mib}MiB")
    return status


def extract_epsilon(output) -> torch.Tensor:
    if hasattr(output, "sample"):
        return output.sample
    if isinstance(output, tuple) and output:
        return output[0]
    raise RuntimeError("U-Net did not return an epsilon sample")

