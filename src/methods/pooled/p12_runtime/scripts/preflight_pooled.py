#!/usr/bin/env python3
"""Minimal P12 base/projection/sampler preflight; no optimizer updates."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P12 = ROOT / "deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
BASE = P10 / "assets/ema_converted_base"
BASE_WEIGHT = BASE / "diffusion_pytorch_model.bin"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
sys.path.insert(0, str(FIXED))
sys.path.insert(0, str(P12 / "scripts"))

import torch
from diffusers import DDPMPipeline
from train_pooled_deme import sample_training_timesteps


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_status() -> dict:
    row = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID,
         "--query-gpu=uuid,name,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {"uuid": row[0].strip(), "name": row[1].strip(),
            "memory_free_mib": int(row[2]), "utilization_percent": int(row[3])}


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P12 preflight must expose only the authorized GPU0")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("Unexpected authorized GPU model")
    gpu_before = gpu_status()
    if gpu_before["memory_free_mib"] < 4000:
        raise RuntimeError(f"Shared GPU memory is below the previously proven 4 GiB floor: {gpu_before}")

    base_state = torch.load(BASE_WEIGHT, map_location="cpu")
    pipe = DDPMPipeline.from_pretrained(str(BASE), local_files_only=True)
    unet = pipe.unet.eval()
    loaded = unet.state_dict()
    if len(base_state) != 328 or set(loaded) != set(base_state):
        raise RuntimeError(f"EMA base key/tensor mismatch: file={len(base_state)} loaded={len(loaded)}")
    if any(not torch.equal(loaded[key].cpu(), value.cpu()) for key, value in base_state.items()):
        raise RuntimeError("Loaded EMA U-Net does not exactly match its checkpoint file")

    teacher = copy.deepcopy(unet).eval()
    teacher.requires_grad_(False)
    if any(parameter.requires_grad for parameter in teacher.parameters()):
        raise RuntimeError("Teacher is not fully frozen")

    student = copy.deepcopy(unet)
    student.add_adapters()
    student.eval()
    parameter_count = sum(parameter.numel() for parameter in student.parameters())
    trainable_count = sum(parameter.numel() for parameter in student.parameters() if parameter.requires_grad)
    if len(student.adapter_list) != 9 or trainable_count != 36_237_827:
        raise RuntimeError(
            f"Unexpected pooled Student structure: adapters={len(student.adapter_list)}, trainable={trainable_count}"
        )

    device = torch.device("cuda:0")
    base_gpu = unet.to(device)
    student_gpu = student.to(device)
    generator = torch.Generator(device=device).manual_seed(20261110)
    probe = torch.randn((2, 3, 32, 32), generator=generator, device=device)
    timesteps = torch.tensor([17, 731], dtype=torch.long, device=device)
    with torch.inference_mode():
        base_output = base_gpu(probe, timesteps).sample
        student_output = student_gpu(probe, timesteps).sample
    identity_max_abs = float((base_output - student_output).abs().max().item())
    if identity_max_abs > 1e-6:
        raise RuntimeError(f"Identity projections changed the base function: max_abs={identity_max_abs}")

    random.seed(20261110)
    torch.manual_seed(20261110)
    region_count = [0, 0, 0, 0]
    mode_count = {"global": 0, "local": 0}
    local_range_failures = 0
    for _ in range(10_000):
        values, descriptor = sample_training_timesteps(
            num_train_timesteps=1000, batch_size=16, device=torch.device("cpu"),
            kd_low=0, kd_high=1000, kd_global_ratio=0.4, pooled=True,
        )
        region = int(descriptor[0])
        mode = descriptor[1]
        region_count[region] += 1
        mode_count["global" if mode == "G" else "local"] += 1
        if mode == "L" and not bool(((values >= region * 250) & (values < (region + 1) * 250)).all()):
            local_range_failures += 1
    observed_global = mode_count["global"] / 10_000
    if min(region_count) < 2_300 or max(region_count) > 2_700:
        raise RuntimeError(f"Pooled interval selection is not near uniform: {region_count}")
    if abs(observed_global - 0.4) > 0.02 or local_range_failures:
        raise RuntimeError(f"Pooled sampler audit failed: {mode_count}, local failures={local_range_failures}")

    output = {
        "status": "passed",
        "base_checkpoint": str(BASE_WEIGHT.resolve()),
        "base_sha256": sha256(BASE_WEIGHT),
        "strict_base_tensor_count": len(base_state),
        "student_state_tensor_count": len(student.state_dict()),
        "projection_layers": len(student.adapter_list),
        "student_parameter_count": parameter_count,
        "trainable_parameter_count": trainable_count,
        "teacher_frozen": all(not p.requires_grad for p in teacher.parameters()),
        "identity_projection_probe_timesteps": [17, 731],
        "identity_projection_max_abs_difference": identity_max_abs,
        "sampler_probe_microbatches": 10_000,
        "sampler_region_count": region_count,
        "sampler_global_local_count": mode_count,
        "sampler_observed_global_ratio": observed_global,
        "sampler_local_range_failures": local_range_failures,
        "gpu_uuid": GPU_UUID,
        "gpu_before": gpu_before,
        "gpu_after": gpu_status(),
    }
    path = P12 / "runs/preflight.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
