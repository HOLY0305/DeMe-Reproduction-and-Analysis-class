#!/usr/bin/env python3
"""Held-out CIFAR-10 noise-prediction MSE by timestep range for existing models."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
RUNS = P11 / "runs"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
EMA_BASE = P10 / "assets/ema_converted_base"
HUB_BASE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
TEST_DIR = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_test"
OLD_FULL_RUN = ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
SEED = 20261109
PER_BAND = 128
RANGES = ((0, 250), (250, 500), (500, 750), (750, 1000))
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED))

import numpy as np
import torch
from PIL import Image
from diffusers import DDPMPipeline, DDPMScheduler


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gpu_status():
    values = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID,
         "--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {"uuid": values[0].strip(), "name": values[1].strip(),
            "used_mib": int(values[2]), "free_mib": int(values[3]),
            "utilization_percent": int(values[4])}


def wait_for_memory(min_free_mib=4000):
    import time
    while True:
        state = gpu_status()
        if state["free_mib"] >= min_free_mib:
            return state
        print(f"Waiting on authorized GPU0; free={state['free_mib']} MiB. Shared tasks untouched.", flush=True)
        time.sleep(30)


def load_result_model(base: str, checkpoint_path: Path | None = None):
    """Instantiate the pinned U-Net and strictly load a raw or DeMe state dict."""
    base_path = EMA_BASE if base == "ema" else HUB_BASE
    unet = DDPMPipeline.from_pretrained(str(base_path), local_files_only=True).unet
    if checkpoint_path is None:
        return unet

    # Full DeMe checkpoints are state_dicts with nine channel-wise projections.
    # Recreate that structure before strict loading; torch.load alone is not a model.
    unet.add_adapters()
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, torch.nn.Module):
        state = state.state_dict()
    result = unet.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Strict checkpoint load failed for {checkpoint_path}: {result}")
    return unet


def selected_test_images():
    paths = sorted(TEST_DIR.glob("*.png"))
    if len(paths) < 10_000:
        raise RuntimeError(f"Expected CIFAR-10 test split, found {len(paths)} images")
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(paths))[:PER_BAND * len(RANGES)]
    chosen = [paths[int(i)] for i in indices]
    images = []
    records = []
    for p in chosen:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        if arr.shape != (32, 32, 3):
            raise RuntimeError(f"Unexpected test image shape {p}: {arr.shape}")
        images.append(torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div(127.5).sub(1))
        records.append({"path": str(p.resolve()), "sha256": sha256_file(p)})
    return torch.stack(images), records


def build_noise_timestep_bank():
    cpu_gen = torch.Generator(device="cpu").manual_seed(SEED)
    x0_cpu, image_records = selected_test_images()
    timesteps = []
    for low, high in RANGES:
        timesteps.append(torch.randint(low, high, (PER_BAND,), generator=cpu_gen, dtype=torch.long))
    t_cpu = torch.cat(timesteps)
    noise_cpu = torch.randn(x0_cpu.shape, generator=cpu_gen, dtype=torch.float32)
    return x0_cpu, noise_cpu, t_cpu, image_records


def main():
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--ema-scale", choices=["0.5", "0.75"], default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("MSE analysis must expose only the authorized GPU0.")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("Unexpected GPU model.")
    before = wait_for_memory()
    device = torch.device("cuda:0")
    x0_cpu, noise_cpu, t_cpu, image_records = build_noise_timestep_bank()
    x0, noise, t = x0_cpu.to(device), noise_cpu.to(device), t_cpu.to(device)
    scheduler = DDPMScheduler.from_pretrained(str(EMA_BASE), subfolder="scheduler", local_files_only=True)
    alpha = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    xt = alpha[t].sqrt().view(-1, 1, 1, 1) * x0 + (1 - alpha[t]).sqrt().view(-1, 1, 1, 1) * noise
    band_index = torch.repeat_interleave(torch.arange(4), PER_BAND).to(device)
    checkpoints = {
        f"branch_{i}": (P10_RUN if base == "ema" else OLD_FULL_RUN)
        / f"branch_{i:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        for base in ("ema",) for i in range(4)
    }
    p10_equal = json.loads((P10_RUN / "evaluation/ema_deme_equal_p50/result.json").read_text())
    old_equal = json.loads((OLD_FULL_RUN / "evaluation/final_fid.json").read_text())
    models = [
        ("ema_raw", "ema", None),
        ("branch_0", "ema", checkpoints["branch_0"]),
        ("branch_1", "ema", checkpoints["branch_1"]),
        ("branch_2", "ema", checkpoints["branch_2"]),
        ("branch_3", "ema", checkpoints["branch_3"]),
        ("ema_equal", "ema", Path(p10_equal["model_checkpoint"])),
        ("nonema_raw", "nonema", None),
        ("nonema_equal", "nonema", Path(old_equal["merged_weights"])),
    ]
    registry_path = RUNS / "merge_models/merge_registry.json"
    registry = json.loads(registry_path.read_text())
    if args.ema_scale is not None:
        models.append((f"ema_scale_{args.ema_scale}", "ema",
                       Path(registry["ema"][args.ema_scale]["model_checkpoint"])))

    stats = {}
    model_hashes = {}
    model_paths = {}
    for name, base, path in models:
        source_path = path
        if source_path is None:
            source_path = (EMA_BASE / "diffusion_pytorch_model.bin" if base == "ema"
                           else HUB_BASE / "diffusion_pytorch_model.safetensors")
        model_paths[name] = str(source_path.resolve())
        model_hashes[name] = sha256_file(source_path)
        wait_for_memory()
        model = load_result_model(base, path)
        model = model.eval().to(device)
        per_sample = []
        with torch.inference_mode():
            for first in range(0, len(x0), 32):
                pred = model(xt[first:first + 32], t[first:first + 32]).sample
                mse = (pred.float() - noise[first:first + 32]).square().mean(dim=(1, 2, 3))
                per_sample.extend(mse.cpu().tolist())
        per_sample = np.asarray(per_sample, dtype=np.float64)
        rows = []
        for band, (low, high) in enumerate(RANGES):
            values = per_sample[band_index.cpu().numpy() == band]
            rows.append({
                "timestep_range": [low, high],
                "sample_count": int(len(values)),
                "mean_noise_prediction_mse": float(values.mean()),
                "std_across_examples": float(values.std(ddof=1)),
                "standard_error": float(values.std(ddof=1) / np.sqrt(len(values))),
            })
        stats[name] = rows
        del model
        torch.cuda.empty_cache()

    output = {
        "task": "P11 held-out CIFAR-10 timestep noise-prediction MSE",
        "test_split": str(TEST_DIR.resolve()),
        "unique_test_images": len(image_records),
        "test_image_manifest": image_records,
        "seed": SEED,
        "samples_per_timestep_bin": PER_BAND,
        "timestep_ranges": [list(x) for x in RANGES],
        "noise_bank_sha256": hashlib.sha256(noise_cpu.contiguous().numpy().tobytes()).hexdigest(),
        "timestep_samples_by_bin": [x.tolist() for x in torch.split(t_cpu, PER_BAND)],
        "schedule_config": dict(scheduler.config),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "model_checkpoint_paths": model_paths,
        "model_checkpoint_hashes": model_hashes,
        "group_mse": stats,
        "gpu_uuid": GPU_UUID,
        "gpu_before": before,
        "gpu_after": gpu_status(),
        "interpretation_limit": "Noise-prediction MSE is a local denoising diagnostic, not a substitute for generated-sample FID.",
    }
    path = RUNS / "heldout_noise_prediction_mse.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
