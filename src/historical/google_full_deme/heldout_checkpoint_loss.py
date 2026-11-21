#!/usr/bin/env python3
"""Paired held-out DeMe objective for the existing 8K/10K/12K checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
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
TEST_DIR = EXPERIMENT / "assets" / "cifar10" / "cifar10_imagefolder_test"
RUN_ROOT = EXPERIMENT / "runs" / "formal_baseline_20261022"
OUTPUT_DIR = RUN_ROOT / "ma_ba_heldout_loss_20261023"
STEPS = (8000, 10000, 12000)
N_IMAGES = 10000
BATCH_SIZE = 8
GLOBAL_RATIO = 0.4
MIN_FREE_MIB = 3000


def log(message: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_memory() -> tuple[int, int, int]:
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            GPU_UUID,
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    total, used, free = (int(value.strip()) for value in text.split(","))
    return total, used, free


def load_test_images():
    import numpy as np
    from PIL import Image

    files = sorted(TEST_DIR.glob("*.png"))
    if len(files) != N_IMAGES:
        raise RuntimeError(f"Expected {N_IMAGES} held-out PNGs, found {len(files)} in {TEST_DIR}")
    pixels = np.empty((N_IMAGES, 32, 32, 3), dtype=np.uint8)
    for index, path in enumerate(files):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if rgb.size != (32, 32):
                raise RuntimeError(f"Unexpected held-out image size at {path}: {rgb.size}")
            pixels[index] = np.asarray(rgb, dtype=np.uint8)
    return pixels, files


def make_probe(branch: int, low: int, high: int, noise_seed: int):
    import numpy as np
    import torch

    generator = torch.Generator(device="cpu").manual_seed(noise_seed + branch)
    n_global = int(round(N_IMAGES * GLOBAL_RATIO))
    n_local = N_IMAGES - n_global
    if n_global % 2 or n_local % 2:
        raise ValueError("Antithetic timestep probe requires even global and local counts")
    global_half = torch.randint(0, 500, (n_global // 2,), generator=generator)
    global_t = torch.cat([global_half, 999 - global_half])
    local_half = torch.randint(low, high, (n_local // 2,), generator=generator)
    local_t = torch.cat([local_half, low + high - 1 - local_half])
    timesteps = torch.cat([global_t, local_t])
    permutation = torch.randperm(N_IMAGES, generator=generator)
    timesteps = timesteps[permutation]
    noise = torch.randn((N_IMAGES, 3, 32, 32), generator=generator, dtype=torch.float32)
    noise = noise[permutation].numpy()
    return timesteps.numpy().astype(np.int64), noise


def evaluate_checkpoint(model, teacher, scheduler, images_u8, timesteps, noise, checkpoint: Path, device):
    import numpy as np
    import torch

    load_start = time.monotonic()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, torch.nn.Module):
        state = state.state_dict()
    model.load_state_dict(state, strict=True)
    model.eval()
    del state
    load_seconds = time.monotonic() - load_start

    noise_losses = np.empty(N_IMAGES, dtype=np.float32)
    kd_losses = np.empty(N_IMAGES, dtype=np.float32)
    elapsed_start = time.monotonic()
    with torch.inference_mode():
        for start in range(0, N_IMAGES, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, N_IMAGES)
            clean = torch.from_numpy(images_u8[start:stop]).to(device=device, dtype=torch.float32)
            clean = clean.permute(0, 3, 1, 2).div_(255.0).mul_(2.0).sub_(1.0)
            batch_noise = torch.from_numpy(noise[start:stop]).to(device=device)
            batch_t = torch.from_numpy(timesteps[start:stop]).to(device=device, dtype=torch.long)
            noisy = scheduler.add_noise(clean, batch_noise, batch_t)
            teacher_pred = teacher(noisy, batch_t).sample
            student_pred = model(noisy, batch_t).sample
            noise_loss = (student_pred - batch_noise).square().mean(dim=(1, 2, 3))
            kd_loss = (student_pred - teacher_pred).square().mean(dim=(1, 2, 3))
            noise_losses[start:stop] = noise_loss.float().cpu().numpy()
            kd_losses[start:stop] = kd_loss.float().cpu().numpy()
            if stop == N_IMAGES or stop % 1600 == 0:
                log(f"{checkpoint.parents[3].name} processed {stop}/{N_IMAGES} held-out images")

    result = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "load_seconds": load_seconds,
        "evaluation_seconds": time.monotonic() - elapsed_start,
        "noise_mse_mean": float(noise_losses.mean()),
        "teacher_consistency_mse_mean": float(kd_losses.mean()),
        "deme_objective_mean": float((noise_losses + kd_losses).mean()),
    }
    return result, noise_losses, kd_losses


def main() -> None:
    import numpy as np
    import torch

    global RUN_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--noise-seed", type=int, default=2026102300)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--cost-measure", choices=("wall", "sm-active"), default="wall")
    args = parser.parse_args()
    output_dir = args.output_dir
    RUN_ROOT = args.run_root.resolve()

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing result directory: {output_dir}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Probe requires only the explicitly authorized CUDA device")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected visible GPU: {torch.cuda.get_device_name(0)}")
    total, used, free = gpu_memory()
    log(f"authorized GPU memory total={total} used={used} free={free} MiB")
    if free < MIN_FREE_MIB:
        raise RuntimeError(f"Insufficient shared GPU memory: free={free} MiB, required={MIN_FREE_MIB} MiB")

    sys.path.insert(0, str(FIXED_SOURCE))
    from diffusers import DDPMPipeline, DDPMScheduler

    torch.set_num_threads(4)
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    manifest_path = TEST_DIR / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    images_u8, image_files = load_test_images()
    output_dir.mkdir(parents=True)
    log(f"loaded {len(image_files)} held-out CIFAR-10 images from {manifest.get('revision')}")

    base_pipe = DDPMPipeline.from_pretrained(str(MODEL_DIR), local_files_only=True)
    teacher = base_pipe.unet.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    model = DDPMPipeline.from_pretrained(str(MODEL_DIR), local_files_only=True).unet
    model.add_adapters()
    model = model.to(device).eval()
    scheduler = DDPMScheduler.from_pretrained(str(MODEL_DIR), subfolder="scheduler", local_files_only=True)

    runs = {}
    arrays = {}
    bounds = {0: (0, 250), 1: (250, 500), 2: (500, 750), 3: (750, 1000)}
    peak_allocated = 0
    peak_reserved = 0
    for branch, (low, high) in bounds.items():
        timesteps, noise = make_probe(branch, low, high, args.noise_seed)
        timestep_counts = {"global": int(N_IMAGES * GLOBAL_RATIO), "local": int(N_IMAGES * (1.0 - GLOBAL_RATIO))}
        branch_results = []
        for step in STEPS:
            checkpoint = RUN_ROOT / f"branch_{branch:02d}" / "output" / f"checkpoint-{step}" / "unet_ema_lora" / "diffusion_pytorch_model.bin"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            result, noise_losses, kd_losses = evaluate_checkpoint(
                model, teacher, scheduler, images_u8, timesteps, noise, checkpoint, device
            )
            key = f"branch_{branch:02d}_step_{step}"
            arrays[f"{key}_noise_mse"] = noise_losses
            arrays[f"{key}_teacher_consistency_mse"] = kd_losses
            arrays[f"{key}_objective"] = noise_losses + kd_losses
            branch_results.append({"step": step, **result})
            peak_allocated = max(peak_allocated, int(torch.cuda.max_memory_allocated(device)))
            peak_reserved = max(peak_reserved, int(torch.cuda.max_memory_reserved(device)))
            torch.cuda.reset_peak_memory_stats(device)
        runs[str(branch)] = {
            "timestep_range": [low, high],
            "probe_timesteps": {"global_ratio": GLOBAL_RATIO, "counts": timestep_counts},
            "checkpoints": branch_results,
        }
        log(f"branch {branch} held-out objective means: " + ", ".join(f"{r['step']}={r['deme_objective_mean']:.8f}" for r in branch_results))

    wall_seconds = {}
    sm_active_seconds = {}
    for branch in range(4):
        branch_root = RUN_ROOT / f"branch_{branch:02d}"
        wall_seconds[str(branch)] = checkpoint_interval_seconds(branch_root)
        sm_active_seconds[str(branch)] = checkpoint_interval_sm_active_seconds(branch_root)
    seconds = sm_active_seconds if args.cost_measure == "sm-active" else wall_seconds

    utility = {}
    for branch in range(4):
        branch_key = str(branch)
        steps = runs[branch_key]["checkpoints"]
        a = arrays[f"branch_{branch:02d}_step_8000_objective"] - arrays[f"branch_{branch:02d}_step_10000_objective"]
        b = arrays[f"branch_{branch:02d}_step_10000_objective"] - arrays[f"branch_{branch:02d}_step_12000_objective"]
        t_a = seconds[branch_key]["8000_to_10000"]
        t_b = seconds[branch_key]["10000_to_12000"]
        pointwise = 0.5 * (a / t_a + b / t_b)
        utility[branch_key] = {
            "8000_to_10000_loss_reduction": float(a.mean()),
            "8000_to_10000_loss_reduction_per_second": float(a.mean() / t_a),
            "10000_to_12000_loss_reduction": float(b.mean()),
            "10000_to_12000_loss_reduction_per_second": float(b.mean() / t_b),
            "mean_two_interval_utility_per_second": float(pointwise.mean()),
            "utility_standard_error": float(pointwise.std(ddof=1) / np.sqrt(N_IMAGES)),
        }
    utility_order = sorted(range(4), key=lambda branch: utility[str(branch)]["mean_two_interval_utility_per_second"], reverse=True)
    receiver, donor = utility_order[0], utility_order[-1]
    paired_delta = (
        0.5 * (
            (
                arrays[f"branch_{receiver:02d}_step_8000_objective"]
                - arrays[f"branch_{receiver:02d}_step_10000_objective"]
            ) / seconds[str(receiver)]["8000_to_10000"]
            + (
                arrays[f"branch_{receiver:02d}_step_10000_objective"]
                - arrays[f"branch_{receiver:02d}_step_12000_objective"]
            ) / seconds[str(receiver)]["10000_to_12000"]
            - (
                arrays[f"branch_{donor:02d}_step_8000_objective"]
                - arrays[f"branch_{donor:02d}_step_10000_objective"]
            ) / seconds[str(donor)]["8000_to_10000"]
            - (
                arrays[f"branch_{donor:02d}_step_10000_objective"]
                - arrays[f"branch_{donor:02d}_step_12000_objective"]
            ) / seconds[str(donor)]["10000_to_12000"]
        )
    )
    delta_mean = float(paired_delta.mean())
    delta_se = float(paired_delta.std(ddof=1) / np.sqrt(N_IMAGES))
    selection = {
        "utility_order_high_to_low": utility_order,
        "receiver_branch": receiver,
        "donor_branch": donor,
        "paired_receiver_minus_donor_utility_per_second": delta_mean,
        "paired_standard_error": delta_se,
        "paired_95pct_interval": [delta_mean - 1.96 * delta_se, delta_mean + 1.96 * delta_se],
        "allocation_vector_if_signal_clear": [12 if b == receiver else 8 if b == donor else 10 for b in range(4)],
        "decision_rule": "Use the loss-guided transfer only if the paired 95% interval for high-minus-low utility is wholly above zero; otherwise do not choose a direction from this probe.",
    }

    np.savez_compressed(output_dir / "per_example_losses.npz", **arrays)
    metadata = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu_uuid": GPU_UUID,
        "gpu_name": torch.cuda.get_device_name(0),
        "probe_images": N_IMAGES,
        "test_dataset": manifest,
        "test_manifest_sha256": sha256(manifest_path),
        "test_image_order": "lexicographic PNG filename order",
        "objective": "MSE(student_eps, sampled_noise) + MSE(student_eps, teacher_eps), matching the fixed trainer loss + KD output loss",
        "global_timestep_ratio": GLOBAL_RATIO,
        "branch_ranges": {str(key): list(value) for key, value in bounds.items()},
        "probe_noise_seed": args.noise_seed,
        "paired_inputs_across_checkpoints": True,
        "batch_size": BATCH_SIZE,
        "timestep_counts_by_branch": {key: value["probe_timesteps"] for key, value in runs.items()},
        "checkpoint_wall_seconds": wall_seconds,
        "checkpoint_sm_active_seconds": sm_active_seconds,
        "utility_cost_measure": args.cost_measure,
        "branches": runs,
        "branch_marginal_utility": utility,
        "allocation_decision": selection,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "per_example_arrays": str((output_dir / "per_example_losses.npz").resolve()),
    }
    (output_dir / "result.json").write_text(json.dumps(metadata, indent=2) + "\n")
    log(json.dumps({"status": "completed", "result": str(output_dir / 'result.json'), "allocation_decision": selection}, sort_keys=True))


def checkpoint_interval_seconds(branch_root: Path) -> dict[str, float]:
    """Parse active optimizer-step timestamps, excluding restart downtime."""
    import re
    import numpy as np

    attempts: dict[Path, dict[int, datetime]] = {}
    for log_path in sorted(branch_root.glob("train_attempt_*.log")):
        records: dict[int, datetime] = {}
        for line in log_path.open(errors="replace"):
            match = re.search(r"(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}).*STEP_METRICS (\{.*\})", line)
            if not match:
                continue
            try:
                metrics = json.loads(match.group(2))
                step = int(metrics["step"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            stamp = datetime.strptime(match.group(1), "%m/%d/%Y %H:%M:%S").replace(tzinfo=timezone.utc)
            records[step] = stamp
        attempts[log_path] = records
    result = {}
    for start, end, key in ((8000, 10000, "8000_to_10000"), (10000, 12000, "10000_to_12000")):
        start_attempt = next((records for records in attempts.values() if start in records), None)
        end_attempt = next((records for records in reversed(list(attempts.values())) if end in records), None)
        if start_attempt is None or end_attempt is None:
            raise RuntimeError(f"Missing optimizer-step timestamps {start}/{end} in {branch_root}")
        if start_attempt is end_attempt:
            result[key] = (end_attempt[end] - start_attempt[start]).total_seconds()
        else:
            resumed_steps = sorted(step for step in end_attempt if start < step <= end)
            if not resumed_steps or resumed_steps[-1] != end:
                raise RuntimeError(f"Missing resumed optimizer steps for {start}->{end} in {branch_root}")
            first_step = resumed_steps[0]
            # The resumed log starts after the checkpoint at `start`; include the first
            # resumed update using the median duration of the next 100 logged updates.
            timed = [step for step in resumed_steps if step <= min(end, first_step + 100)]
            deltas = [
                (end_attempt[b] - end_attempt[a]).total_seconds() / (b - a)
                for a, b in zip(timed, timed[1:])
                if end_attempt[b] > end_attempt[a]
            ]
            if not deltas:
                raise RuntimeError(f"Could not estimate first resumed update time for {start}->{end}")
            result[key] = (end_attempt[end] - end_attempt[first_step]).total_seconds() + float(np.median(deltas))
        if result[key] <= 0:
            raise RuntimeError(f"Nonpositive measured checkpoint interval {key} in {branch_root}")
    return result


def checkpoint_interval_sm_active_seconds(branch_root: Path) -> dict[str, float]:
    """Integrate this trainer PID's sampled SM utilization between checkpoint steps."""
    import re

    step_times: dict[int, float] = {}
    local_tz = ZoneInfo("Asia/Hong_Kong")
    for log_path in sorted(branch_root.glob("train_attempt_*.log")):
        for line in log_path.open(errors="replace"):
            match = re.search(r"(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}).*STEP_METRICS (\{.*\})", line)
            if not match:
                continue
            try:
                step = int(json.loads(match.group(2))["step"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            stamp = datetime.strptime(match.group(1), "%m/%d/%Y %H:%M:%S").replace(tzinfo=local_tz)
            step_times[step] = stamp.timestamp()

    pmon_path = branch_root / "pmon_timed.csv"
    if not pmon_path.is_file():
        pmon_path = branch_root / "pmon_process.csv"
    if not pmon_path.is_file():
        raise FileNotFoundError(f"Missing per-process pmon log for {branch_root}")
    samples = []
    for line in pmon_path.read_text(errors="replace").splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3:
            continue
        try:
            stamp = int(fields[0])
            sm_percent = float(fields[2])
        except ValueError:
            continue
        samples.append((stamp, sm_percent))

    result = {}
    for start, end, key in ((8000, 10000, "8000_to_10000"), (10000, 12000, "10000_to_12000")):
        if start not in step_times or end not in step_times:
            raise RuntimeError(f"Missing optimizer-step timestamps {start}/{end} in {branch_root}")
        low, high = step_times[start], step_times[end]
        active = sum(sm / 100.0 for stamp, sm in samples if low <= stamp < high)
        if active <= 0:
            raise RuntimeError(f"No per-process SM-active samples between {start} and {end} in {branch_root}")
        result[key] = active
    return result


if __name__ == "__main__":
    main()
