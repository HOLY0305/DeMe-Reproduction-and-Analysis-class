#!/usr/bin/env python3
"""Compare global held-out epsilon loss for existing DeMe merged checkpoints."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
EXPERIMENT = ROOT / "deliverables" / "DEME_REAL_EXPERIMENT_20261022"
RUN_ROOT = EXPERIMENT / "runs" / "formal_baseline_20261022"
EVAL_ROOT = RUN_ROOT / "evaluation"
FIXED_SOURCE = ROOT / "deliverables" / "P06_20261020_01" / "source" / "patched"
MODEL_DIR = EXPERIMENT / "assets" / "model" / "google-ddpm-cifar10-32-267b167"
TEST_DIR = EXPERIMENT / "assets" / "cifar10" / "cifar10_imagefolder_test"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
HORIZON = EVAL_ROOT / "horizon_sensitivity_20261023"
OUTPUT = EVAL_ROOT / "merged_validation_loss_horizon_20261024.json"
LOSSES = EVAL_ROOT / "merged_validation_loss_horizon_20261024.npz"
CANDIDATES = {
    "equal_10k": {
        "path": HORIZON / "equal_10k" / "merge_50k" / "diffusion_pytorch_model.bin",
        "updates": [10000, 10000, 10000, 10000],
        "fid_5k": 15.163545312603674,
        "fid_50k": 10.521879858449893,
    },
    "branch0_plus2k_branch2_minus2k": {
        "path": EVAL_ROOT / "search" / "horizon_branch0_plus2k_branch2_minus2k" / "merge" / "diffusion_pytorch_model.bin",
        "updates": [12000, 10000, 8000, 10000],
        "fid_5k": 15.246626799245746,
        "fid_50k": None,
    },
    "branch2_plus2k_branch0_minus2k": {
        "path": HORIZON / "branch2_plus2k_branch0_minus2k" / "merge_50k" / "diffusion_pytorch_model.bin",
        "updates": [8000, 10000, 12000, 10000],
        "fid_5k": 15.08221655527177,
        "fid_50k": 10.470780780702398,
    },
}

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["TORCH_HOME"] = str(RUN_ROOT / "torch_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED_SOURCE) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED_SOURCE))
sys.path.insert(0, str(RUN_ROOT))

import numpy as np
import torch
from PIL import Image

from evaluate_and_merge import make_pipeline


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}", flush=True)


def load_test_images() -> torch.Tensor:
    paths = sorted(TEST_DIR.glob("image_*.png"))
    if len(paths) != 10000:
        raise RuntimeError(f"Expected 10000 CIFAR-10 test images, found {len(paths)}")
    images = np.empty((len(paths), 3, 32, 32), dtype=np.float32)
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if array.shape != (32, 32, 3):
            raise RuntimeError(f"Unexpected image shape at {path}: {array.shape}")
        images[i] = array.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(images)


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly the single authorized GPU to be visible")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected CUDA device: {torch.cuda.get_device_name(0)}")
    free, total = torch.cuda.mem_get_info(0)
    log(f"Authorized GPU memory before evaluation: free={free // 2**20} MiB, total={total // 2**20} MiB")
    if free < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB free on authorized GPU; defer validation-loss analysis")
    for key, spec in CANDIDATES.items():
        if not spec["path"].is_file():
            raise FileNotFoundError(f"Missing saved merge for {key}: {spec['path']}")

    x0_all = load_test_images()
    rng = np.random.default_rng(20261027)
    timesteps_np = np.tile(np.arange(1000, dtype=np.int64), len(x0_all) // 1000)
    rng.shuffle(timesteps_np)
    timestep_all = torch.from_numpy(timesteps_np)
    noise_gen = torch.Generator(device="cpu").manual_seed(20261027)
    noise_all = torch.randn(x0_all.shape, generator=noise_gen, dtype=x0_all.dtype)

    device = torch.device("cuda:0")
    batch_size = 8
    result_losses: dict[str, np.ndarray] = {}
    peak_mib: dict[str, int] = {}
    for name, spec in CANDIDATES.items():
        log(f"Evaluating held-out global epsilon loss: {name}")
        pipeline = make_pipeline(spec["path"])
        pipeline.unet.eval()
        alphas = pipeline.scheduler.alphas_cumprod.detach().to(device=device, dtype=torch.float32)
        pipeline.to(device)
        torch.cuda.reset_peak_memory_stats(device)
        losses = np.empty(len(x0_all), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(x0_all), batch_size):
                end = min(start + batch_size, len(x0_all))
                x0 = x0_all[start:end].to(device)
                noise = noise_all[start:end].to(device)
                timesteps = timestep_all[start:end].to(device)
                alpha = alphas[timesteps].view(-1, 1, 1, 1)
                noised = alpha.sqrt() * x0 + (1.0 - alpha).sqrt() * noise
                pred = pipeline.unet(noised, timesteps).sample
                losses[start:end] = (pred - noise).square().flatten(1).mean(1).cpu().numpy()
                if end % 1000 == 0 or end == len(x0_all):
                    log(f"{name}: {end}/{len(x0_all)} held-out examples")
        result_losses[name] = losses
        peak_mib[name] = int(torch.cuda.max_memory_allocated(device) // 2**20)
        del pipeline
        torch.cuda.empty_cache()
        log(f"{name}: global mean epsilon loss={float(losses.mean()):.9f}; peak allocated={peak_mib[name]} MiB")

    keys = list(CANDIDATES)
    reps = 5000
    rng = np.random.default_rng(20261028)
    n = len(x0_all)
    differences: dict[str, dict[str, float | list[float]]] = {}
    anchor = keys[0]
    for name in keys[1:]:
        observed = result_losses[name] - result_losses[anchor]
        boot = np.empty(reps, dtype=np.float64)
        for b in range(reps):
            idx = rng.integers(0, n, size=n)
            boot[b] = observed[idx].mean()
        q025, q975 = np.percentile(boot, [2.5, 97.5])
        differences[name] = {
            "delta_loss_vs_equal": float(observed.mean()),
            "paired_image_bootstrap_95_percentile_ci": [float(q025), float(q975)],
            "fraction_bootstrap_delta_below_zero_not_a_p_value": float(np.mean(boot < 0)),
        }

    payload = {
        "analysis": "existing merged checkpoints; held-out CIFAR-10 test images; uniform-over-timestep epsilon prediction loss",
        "dataset": {
            "path": str(TEST_DIR.resolve()),
            "images": n,
            "resolution": [32, 32],
            "split": "test",
            "all_1000_timesteps_stratified": True,
            "examples_per_timestep": 10,
            "timesteps_seed": 20261027,
            "noise_seed": 20261027,
        },
        "scope": "A small post-hoc proxy check on one training trajectory; does not validate online allocation or training-seed generalization",
        "loss": "per-image mean squared epsilon-prediction error, averaged uniformly over timesteps",
        "batch_size": batch_size,
        "candidates": {
            name: {
                "updates": spec["updates"],
                "global_validation_epsilon_loss": float(result_losses[name].mean()),
                "standard_error_across_test_images": float(result_losses[name].std(ddof=1) / np.sqrt(n)),
                "fid_5k_existing": spec["fid_5k"],
                "fid_50k_existing": spec["fid_50k"],
                "peak_allocated_gpu_mib": peak_mib[name],
            }
            for name, spec in CANDIDATES.items()
        },
        "paired_loss_differences_vs_equal": differences,
        "bootstrap_replicates": reps,
        "bootstrap_seed": 20261028,
        "artifacts": {
            "per_example_losses_npz": str(LOSSES.resolve()),
            "result_json": str(OUTPUT.resolve()),
        },
    }
    np.savez(LOSSES, **result_losses)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
