#!/usr/bin/env python3
"""50K raw-pretrained DDPM control using the exact formal DeMe FID protocol."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "deliverables" / "DEME_REAL_EXPERIMENT_20261022"
FIXED_SOURCE = ROOT / "deliverables" / "P06_20261020_01" / "source" / "patched"
MODEL_DIR = EXPERIMENT / "assets" / "model" / "google-ddpm-cifar10-32-267b167"
REAL_DIR = EXPERIMENT / "assets" / "cifar10" / "cifar10_imagefolder_train"
RUN_ROOT = EXPERIMENT / "runs" / "formal_baseline_20261022"
EVAL_ROOT = RUN_ROOT / "evaluation"
REFERENCE_STATS = EVAL_ROOT / "reference" / "cifar10_train_pytorch_fid_v030.npz"
OUTPUT_DIR = EVAL_ROOT / "raw_ddpm_control_50k"
LOG_PATH = RUN_ROOT / "raw_ddpm_control_50k.log"
os.environ.setdefault("TORCH_HOME", str(RUN_ROOT / "torch_cache"))
N_SAMPLES = 50000
SAMPLE_BATCH = 16
FID_BATCH = 32
FID_DIMS = 2048
DDIM_STEPS = 50
SEED = 20261024
MIN_FREE_MIB = 4000


def log(message: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def free_memory_mib() -> int:
    value = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(value)


def wait_for_memory() -> None:
    while True:
        free = free_memory_mib()
        if free >= MIN_FREE_MIB:
            log(f"authorized GPU free memory={free} MiB; required={MIN_FREE_MIB} MiB")
            return
        log(f"waiting for shared GPU memory: free={free} MiB, required={MIN_FREE_MIB} MiB")
        time.sleep(60)


def sample_generation_elapsed_seconds() -> tuple[str | None, str | None, float | None]:
    import re

    if not LOG_PATH.is_file():
        return None, None, None
    start = None
    end = None
    for line in LOG_PATH.open(errors="replace"):
        match = re.search(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+\d\d:\d\d)", line)
        if not match:
            continue
        if start is None and "authorized GPU free memory=" in line:
            start = match.group(1)
        if f"generated {N_SAMPLES}/{N_SAMPLES} raw DDPM images" in line:
            end = match.group(1)
    if start is None or end is None:
        return start, end, None
    elapsed = (
        datetime.fromisoformat(end) - datetime.fromisoformat(start)
    ).total_seconds()
    return start, end, elapsed


def main() -> None:
    import numpy as np
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Raw control requires only the explicitly authorized CUDA device")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected visible GPU: {torch.cuda.get_device_name(0)}")
    if not REFERENCE_STATS.is_file() or not REAL_DIR.is_dir() or not MODEL_DIR.is_dir():
        raise FileNotFoundError("Missing pinned model, CIFAR-10 train data, or cached FID reference statistics")
    wait_for_memory()

    sys.path.insert(0, str(FIXED_SOURCE))
    from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline
    from pytorch_fid import fid_score
    from pytorch_fid.inception import InceptionV3

    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    sample_dir = OUTPUT_DIR / "samples_50k"
    existing_samples = OUTPUT_DIR.exists()
    if existing_samples:
        image_count = sum(1 for path in sample_dir.glob("sample_*.png"))
        marker_count = sum(1 for path in sample_dir.glob("batch_*.complete"))
        temporary_count = sum(1 for path in sample_dir.glob("*.tmp"))
        if image_count != N_SAMPLES or marker_count != (N_SAMPLES + SAMPLE_BATCH - 1) // SAMPLE_BATCH or temporary_count:
            raise RuntimeError(
                f"Existing sample set is incomplete: images={image_count}, markers={marker_count}, temporary={temporary_count}"
            )
        log(f"using existing verified sample set: {image_count} images, {marker_count} batch markers")
    else:
        OUTPUT_DIR.mkdir(parents=True)
        sample_dir.mkdir()
    start_time = time.monotonic()

    torch.cuda.reset_peak_memory_stats(device)
    if not existing_samples:
        source_pipe = DDPMPipeline.from_pretrained(str(MODEL_DIR), local_files_only=True)
        scheduler = DDIMScheduler.from_pretrained(str(MODEL_DIR), subfolder="scheduler", local_files_only=True)
        pipeline = DDIMPipeline(unet=source_pipe.unet, scheduler=scheduler).to(device)
        pipeline.set_progress_bar_config(disable=True)
        del source_pipe

        total_batches = (N_SAMPLES + SAMPLE_BATCH - 1) // SAMPLE_BATCH
        for batch_index in range(total_batches):
            start = batch_index * SAMPLE_BATCH
            stop = min(start + SAMPLE_BATCH, N_SAMPLES)
            marker = sample_dir / f"batch_{batch_index:05d}.complete"
            paths = [sample_dir / f"sample_{index:05d}.png" for index in range(start, stop)]
            generator = torch.Generator(device=device).manual_seed(SEED + batch_index)
            output = pipeline(
                batch_size=stop - start,
                num_inference_steps=DDIM_STEPS,
                generator=generator,
                output_type="pil",
            )
            if len(output.images) != stop - start:
                raise RuntimeError(f"Pipeline returned {len(output.images)} images for batch {batch_index}")
            for image, path in zip(output.images, paths):
                if image.mode != "RGB" or image.size != (32, 32):
                    raise RuntimeError(f"Unexpected sample at {path}: mode={image.mode} size={image.size}")
                temporary = path.with_suffix(".png.tmp")
                image.save(temporary, format="PNG")
                temporary.replace(path)
            marker.write_text(f"samples={stop - start} seed={SEED + batch_index}\n")
            if (batch_index + 1) % 100 == 0 or batch_index + 1 == total_batches:
                log(f"generated {stop}/{N_SAMPLES} raw DDPM images")

        del pipeline
        torch.cuda.empty_cache()
    block_index = InceptionV3.BLOCK_INDEX_BY_DIM[FID_DIMS]
    inception = InceptionV3([block_index]).to(device)
    mean, covariance = fid_score.compute_statistics_of_path(
        str(sample_dir), inception, FID_BATCH, FID_DIMS, device, num_workers=2
    )
    with np.load(REFERENCE_STATS) as stats:
        fid = float(fid_score.calculate_frechet_distance(stats["mu"], stats["sigma"], mean, covariance))
    model_weight_candidates = list(MODEL_DIR.glob("diffusion_pytorch_model.*"))
    if not model_weight_candidates:
        raise RuntimeError(f"No pinned pretrained UNet weights found in {MODEL_DIR}")
    preferred_weights = next((path for path in model_weight_candidates if path.suffix == ".safetensors"), model_weight_candidates[0])
    generation_start, generation_end, generation_seconds = sample_generation_elapsed_seconds()
    result = {
        "status": "completed",
        "control": "raw google/ddpm-cifar10-32, without DeMe updates or adapters",
        "gpu_uuid": GPU_UUID,
        "gpu_name": torch.cuda.get_device_name(0),
        "fid_50k": fid,
        "samples": N_SAMPLES,
        "ddim_steps": DDIM_STEPS,
        "seed": SEED,
        "sample_batch_size": SAMPLE_BATCH,
        "reference_stats": str(REFERENCE_STATS.resolve()),
        "reference_stats_sha256": sha256(REFERENCE_STATS),
        "reference_images": 50000,
        "fid_implementation": "pytorch-fid==0.3.0, InceptionV3 pool3 (2048D)",
        "source_model_dir": str(MODEL_DIR.resolve()),
        "source_unet_weights_preferred_file": str(preferred_weights.resolve()),
        "source_unet_weights_sha256_by_file": {path.name: sha256(path) for path in sorted(model_weight_candidates)},
        "samples_dir": str(sample_dir.resolve()),
        "sample_generation_started_utc": generation_start,
        "sample_generation_completed_utc": generation_end,
        "sample_generation_elapsed_seconds": generation_seconds,
        "fid_computation_seconds_this_pass": time.monotonic() - start_time,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    (OUTPUT_DIR / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    log(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
