#!/usr/bin/env python3
"""Run the source-audited VainF EMA / 100-step uniform DDIM evaluation.

The denoising loop follows the 2023-09-07 VainF Diffusers DDIMPipeline.  The
local P06 pipeline performs an additional unused feature forward per step, so
this small wrapper retains its scheduler/model math while omitting only that
diagnostic forward.  --smoke compares wrapper output to that pipeline directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
P8 = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收"
MODEL_ROOT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
EMA_ROOT = P8 / "assets/ema_diffusers/ddpm_ema_cifar10"
P8_RESULT = P8 / "sampling_probe/ema50k.json"
REFERENCE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
RUN = ROOT / "deliverables/DEME_EMA_100STEP_REPRO_20261108/runs/public_ema_ddim100_paired_50k"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
REFERENCE_SHA256 = "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043"
EMA_WEIGHT_SHA256 = "6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3"
EMA_ARCHIVE_SHA256 = "f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3"
SEED = 20261024
BATCH = 16
COUNT = 50_000
STEPS = 100
MIN_FREE_MIB = 4096


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(value).tobytes())


def gpu_status() -> dict:
    output = subprocess.check_output([
        "nvidia-smi", "-i", GPU_UUID,
        "--query-gpu=uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True).strip()
    fields = [x.strip() for x in output.split(",")]
    return {"uuid": fields[0], "name": fields[1], "memory_total_mib": int(fields[2]),
            "memory_used_mib": int(fields[3]), "memory_free_mib": int(fields[4]),
            "utilization_percent": int(fields[5])}


def require_gpu(stage: str, log_path: Path) -> dict:
    status = gpu_status()
    log(f"GPU {stage}: {json.dumps(status, sort_keys=True)}", log_path)
    if status["memory_free_mib"] < MIN_FREE_MIB:
        raise RuntimeError(
            f"authorized GPU has {status['memory_free_mib']} MiB free (<{MIN_FREE_MIB}); "
            "no other process was touched"
        )
    return status


def log(message: str, log_path: Path) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def load_pipeline(device: torch.device):
    from diffusers import DDIMPipeline, DDIMScheduler, UNet2DModel

    # Keep the official EMA export intact; P8 established this key-only mapping
    # and strict full-state compatibility with the pinned Hub U-Net.
    unet = UNet2DModel.from_pretrained(
        str(MODEL_ROOT), local_files_only=True, torch_dtype=torch.float32
    )
    ema_state = torch.load(str(EMA_ROOT / "unet/diffusion_pytorch_model.bin"), map_location="cpu")
    replacements = ((".to_q.", ".query."), (".to_k.", ".key."),
                    (".to_v.", ".value."), (".to_out.0.", ".proj_attn."))
    mapped = {}
    for key, value in ema_state.items():
        local_key = key
        for exported, local in replacements:
            local_key = local_key.replace(exported, local)
        if local_key in mapped:
            raise RuntimeError(f"EMA key mapping collision at {local_key}")
        mapped[local_key] = value
    load_result = unet.load_state_dict(mapped, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(f"strict EMA load returned {load_result}")
    unet = unet.eval().to(device)

    # The linked VainF launcher loads scheduler/ from the EMA bundle itself.
    scheduler = DDIMScheduler.from_pretrained(
        str(EMA_ROOT), subfolder="scheduler", local_files_only=True
    )
    pipe = DDIMPipeline(unet=unet, scheduler=scheduler).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def set_vainf_uniform_schedule(scheduler, steps: int, device: torch.device) -> list[int]:
    """Exact VainF root-scheduler rule: rounded endpoint linspace, descending."""
    train_steps = int(scheduler.config.num_train_timesteps)
    if steps <= 1 or steps > train_steps:
        raise ValueError(f"invalid inference steps: {steps}")
    step_ratio = (train_steps - 1) / (steps - 1)
    # VainF: np.arange(0, n) * step_ratio, rounded, reversed.
    values = (np.arange(0, steps) * step_ratio).round()[::-1].copy().astype(np.int64)
    values += int(scheduler.config.steps_offset)
    scheduler.num_inference_steps = steps
    scheduler.timesteps = torch.from_numpy(values).to(device)
    return [int(value) for value in values]


def install_vainf_schedule(scheduler, device: torch.device) -> list[int]:
    """Make pipeline.set_timesteps use the exact linked VainF uniform rule."""
    def set_timesteps(num_inference_steps: int, device_arg=None):
        return set_vainf_uniform_schedule(scheduler, num_inference_steps, device_arg or device)
    scheduler.set_timesteps = set_timesteps
    return set_timesteps(STEPS, device)


def transition_audit(scheduler, timesteps: list[int], steps: int) -> dict:
    stride = int(scheduler.config.num_train_timesteps) // steps
    actual_prev = [t - stride for t in timesteps]
    adjacent_next = timesteps[1:] + [None]
    mismatches = [
        {"index": i, "t": timesteps[i], "actual_prev_from_step": actual_prev[i],
         "next_list_timestep": adjacent_next[i]}
        for i in range(len(timesteps) - 1)
        if actual_prev[i] != adjacent_next[i]
    ]
    return {"step_stride_used_by_scheduler": stride,
            "actual_prev_timestep_list": actual_prev,
            "next_list_timestep_list": adjacent_next,
            "adjacent_transition_mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "terminal_timestep": timesteps[-1],
            "terminal_prev_from_step": actual_prev[-1],
            "terminal_uses_final_alpha_cumprod": actual_prev[-1] < 0 and bool(scheduler.config.set_alpha_to_one)}


@torch.inference_mode()
def public_sample(pipe, generator: torch.Generator, *, return_noise: bool = False):
    """VainF pipeline denoising loop, without P06's unused feature forward."""
    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module

    unet, scheduler, device = pipe.unet, pipe.scheduler, pipe.device
    batch_size = 16
    sample_size = unet.config.sample_size
    if isinstance(sample_size, int):
        shape = (batch_size, unet.config.in_channels, sample_size, sample_size)
    else:
        shape = (batch_size, unet.config.in_channels, *sample_size)
    noise = ddim_module.randn_tensor(shape, generator=generator, device=device, dtype=unet.dtype)
    image = noise
    for t in scheduler.timesteps:
        model_output = unet(image, t).sample
        image = scheduler.step(
            model_output, t, image, eta=0.0, use_clipped_model_output=None,
            generator=generator,
        ).prev_sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).numpy()
    pil_images = pipe.numpy_to_pil(image)
    if return_noise:
        return pil_images, noise.detach().cpu().numpy()
    return pil_images


def smoke(log_path: Path, result_path: Path) -> None:
    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module

    device = torch.device("cuda:0")
    before = require_gpu("before smoke", log_path)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA visibility must expose exactly the previously authorized GPU0")
    pipe = load_pipeline(device)
    timesteps = install_vainf_schedule(pipe.scheduler, device)
    audit = transition_audit(pipe.scheduler, timesteps, STEPS)

    captured = {}
    original_randn = ddim_module.randn_tensor
    def record_randn(*args, **kwargs):
        value = original_randn(*args, **kwargs)
        captured["noise"] = value.detach().cpu().numpy()
        return value
    ddim_module.randn_tensor = record_randn
    try:
        g_official = torch.Generator(device=device).manual_seed(SEED)
        official = pipe(batch_size=BATCH, num_inference_steps=STEPS,
                        generator=g_official, eta=0.0, output_type="np").images
    finally:
        ddim_module.randn_tensor = original_randn

    g_wrapper = torch.Generator(device=device).manual_seed(SEED)
    custom_images, custom_noise = public_sample(pipe, g_wrapper, return_noise=True)
    custom = np.stack([np.asarray(image, dtype=np.uint8) for image in custom_images], axis=0)
    official_u8 = np.rint(np.clip(official, 0, 1) * 255.0).astype(np.uint8)
    expected = json.loads(P8_RESULT.read_text(encoding="utf-8"))
    expected_hash = expected["protocol_results"][0]["initial_noise_sha256_by_batch"]["0"]
    actual_hash = array_sha256(captured["noise"])
    custom_hash = array_sha256(custom_noise)
    difference = np.abs(official_u8.astype(np.int16) - custom.astype(np.int16))
    result = {
        "task": "public_ema_ddim100_smoke", "gpu_uuid": GPU_UUID,
        "ema_weight_sha256_from_P8_manifest": EMA_WEIGHT_SHA256,
        "ema_archive_sha256_from_P8_manifest": EMA_ARCHIVE_SHA256,
        "ema_strict_state_load": True,
        "scheduler_loaded_from": str(EMA_ROOT / "scheduler"),
        "steps": STEPS, "timesteps": timesteps, "transition_audit": audit,
        "batch_size": BATCH, "seed": SEED,
        "P8_expected_batch0_noise_sha256": expected_hash,
        "official_pipeline_noise_sha256": actual_hash,
        "wrapper_noise_sha256": custom_hash,
        "P8_noise_match": actual_hash == expected_hash == custom_hash,
        "official_vs_wrapper": {
            "all_uint8_rgb_pixels_identical": bool(np.array_equal(official_u8, custom)),
            "max_abs_uint8_channel_difference": int(difference.max()),
            "mean_abs_uint8_channel_difference": float(difference.mean()),
            "shape": list(custom.shape), "dtype": str(custom.dtype),
            "sample_range": [int(custom.min()), int(custom.max())],
        },
        "gpu_before": before, "gpu_after": gpu_status(),
        "sampler_note": "No scheduler or checkpoint changes; wrapper removes only the unused P06 visual-feature forward.",
    }
    if not result["P8_noise_match"]:
        raise RuntimeError("100-step smoke initial Gaussian does not match P8 noise bank")
    if not result["official_vs_wrapper"]["all_uint8_rgb_pixels_identical"]:
        raise RuntimeError("public-loop wrapper does not match local pipeline output on fixed noise")
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log(f"smoke passed: {json.dumps(result['official_vs_wrapper'], sort_keys=True)}; noise hash matched P8", log_path)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def formal(log_path: Path, result_path: Path) -> None:
    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module

    device = torch.device("cuda:0")
    gpu_before = require_gpu("before formal 50K", log_path)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA visibility must expose exactly the previously authorized GPU0")
    pipe = load_pipeline(device)
    torch.cuda.reset_peak_memory_stats(device)
    timesteps = set_vainf_uniform_schedule(pipe.scheduler, STEPS, device)
    audit = transition_audit(pipe.scheduler, timesteps, STEPS)
    if len(timesteps) != STEPS or len(set(timesteps)) != STEPS or timesteps[0] != 999 or timesteps[-1] != 0:
        raise RuntimeError(f"unexpected VainF uniform endpoint timetable: {timesteps}")

    output_dir = RUN / "samples/process_0"
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = RUN / "progress.json"
    RUN.mkdir(parents=True, exist_ok=True)
    png_files = list(output_dir.glob("sample_*.png"))
    if any(not path.name.removeprefix("sample_").removesuffix(".png").isdigit() for path in png_files):
        raise RuntimeError(f"unexpected files in sample directory {output_dir}")
    noise_hashes: dict[str, str] = {}
    completed = 0
    session_seconds = 0.0
    started = time.perf_counter()
    expected_p8 = json.loads(P8_RESULT.read_text(encoding="utf-8"))["protocol_results"][0]["initial_noise_sha256_by_batch"]
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    batch_count = math.ceil(COUNT / BATCH)
    with torch.inference_mode():
        for batch_index in range(batch_count):
            first = batch_index * BATCH
            size = min(BATCH, COUNT - first)
            names = [output_dir / f"sample_{first + offset:05d}.png" for offset in range(size)]
            if all(path.is_file() for path in names):
                completed += size
                continue
            if any(path.exists() for path in names):
                # Recompute the whole deterministic batch if a previous process
                # stopped while it was being written.
                for path in names:
                    path.unlink(missing_ok=True)
            generator = torch.Generator(device=device).manual_seed(SEED + batch_index)
            batch_started = time.perf_counter()
            images, noise = public_sample(pipe, generator, return_noise=True)
            noise_hash = array_sha256(noise)
            noise_hashes[str(batch_index)] = noise_hash
            if batch_index == 0 and noise_hash != expected_p8["0"]:
                raise RuntimeError(f"P8 paired noise mismatch: {noise_hash} != {expected_p8['0']}")
            for path, image in zip(names, images):
                if image.mode != "RGB" or image.size != (32, 32):
                    raise RuntimeError(f"unexpected generated image {image.mode} {image.size}")
                image.save(path, format="PNG")
            torch.cuda.synchronize(device)
            batch_seconds = time.perf_counter() - batch_started
            session_seconds += batch_seconds
            completed += size
            if completed % 64 == 0 or completed == COUNT:
                log(f"generated {completed}/{COUNT}; latest_batch_seconds={batch_seconds:.2f}", log_path)
            atomic_json(progress_path, {
                "task": "public_ema_ddim100_paired_50k", "completed_images": completed,
                "completed_batches_in_noise_hashes": len(noise_hashes),
                "last_batch_index": batch_index, "batch_seconds_latest": batch_seconds,
                "generation_seconds_this_process": session_seconds,
                "updated_at": time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            })

    torch.cuda.synchronize(device)
    generation_seconds = time.perf_counter() - started
    actual_hashes = {}
    for batch_index in range(batch_count):
        if str(batch_index) in noise_hashes:
            actual_hashes[str(batch_index)] = noise_hashes[str(batch_index)]
        else:
            # Existing batches from an interrupted run used the same fixed seed
            # rule; noise hashes are reconstructed without running the model.
            generator = torch.Generator(device=device).manual_seed(SEED + batch_index)
            shape = (BATCH, pipe.unet.config.in_channels,
                     pipe.unet.config.sample_size, pipe.unet.config.sample_size)
            value = ddim_module.randn_tensor(shape, generator=generator, device=device, dtype=pipe.unet.dtype)
            actual_hashes[str(batch_index)] = array_sha256(value.detach().cpu().numpy())
            del value
    if len(actual_hashes) != batch_count or actual_hashes["0"] != expected_p8["0"]:
        raise RuntimeError("incomplete or unmatched initial-noise bank")
    if COUNT % BATCH:
        raise RuntimeError("this P9 protocol expects exact full batches")

    log("generation complete; beginning FID", log_path)
    gpu_before_fid = require_gpu("before FID-50K", log_path)
    from pytorch_fid import fid_score
    from pytorch_fid.inception import InceptionV3
    with np.load(REFERENCE) as stats:
        ref_mu, ref_sigma = stats["mu"], stats["sigma"]
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device)
    fid_started = time.perf_counter()
    mu, sigma = fid_score.compute_statistics_of_path(
        str(output_dir), inception, 32, 2048, device, num_workers=2
    )
    fid_value = float(fid_score.calculate_frechet_distance(ref_mu, ref_sigma, mu, sigma))
    fid_seconds = time.perf_counter() - fid_started
    del inception
    torch.cuda.empty_cache()

    result = {
        "task": "public_ema_ddim100_paired_50k", "torch": torch.__version__,
        "gpu_uuid": GPU_UUID, "gpu_name": gpu_before["name"],
        "checkpoint_sha256_from_P8_manifest": EMA_WEIGHT_SHA256,
        "checkpoint_source_archive_sha256_from_P8_manifest": EMA_ARCHIVE_SHA256,
        "checkpoint_source": "VainF/Diff-Pruning release v0.0.1; P8 strict-compatible EMA export",
        "sampler_source": "VainF/Diff-Pruning main snapshot at 9f3a3abdd55969b3241f7d15a0c746ebe32dc1c0 (2023-09-02), scripts/sample_ddpm_cifar10_pretrained.sh -> ddpm_sample.py -> Diffusers DDIMPipeline",
        "scheduler_source": str(EMA_ROOT / "scheduler"),
        "sampling_protocol": {
            "schedule": "uniform rounded endpoint linspace, matching VainF root scheduler",
            "steps": STEPS, "timesteps": timesteps, "transition_audit": audit,
            "eta": 0.0, "prediction_type": str(pipe.scheduler.config.prediction_type),
            "num_train_timesteps": int(pipe.scheduler.config.num_train_timesteps),
            "beta_start": float(pipe.scheduler.config.beta_start),
            "beta_end": float(pipe.scheduler.config.beta_end),
            "beta_schedule": str(pipe.scheduler.config.beta_schedule),
            "clip_sample": bool(pipe.scheduler.config.clip_sample),
            "clip_sample_range": float(pipe.scheduler.config.clip_sample_range),
            "set_alpha_to_one": bool(pipe.scheduler.config.set_alpha_to_one),
            "steps_offset": int(pipe.scheduler.config.steps_offset),
            "sample_dtype": str(pipe.unet.dtype), "output": "RGB 32x32 PNG; (x/2+0.5).clamp(0,1), Diffusers numpy_to_pil",
        },
        "sample_count": COUNT, "batch_size": BATCH, "seed": SEED,
        "seed_rule": "torch.Generator(device=cuda:0).manual_seed(seed + batch_index); paired with P8 noise bank",
        "noise_sha256_by_batch": actual_hashes,
        "P8_batch0_noise_hash_match": actual_hashes["0"] == expected_p8["0"],
        "fid_reference": str(REFERENCE), "fid_reference_sha256": REFERENCE_SHA256,
        "fid_impl": "pytorch-fid==0.3.0, InceptionV3 pool3 2048D; same as P8",
        "samples_dir": str(output_dir), "fid": fid_value,
        "generation_seconds_wall_this_run": generation_seconds,
        "sampling_seconds_this_process_batches": session_seconds,
        "fid_seconds": fid_seconds,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "gpu_before": gpu_before, "gpu_before_fid": gpu_before_fid, "gpu_final": gpu_status(),
        "paired_with_P8_50step": True,
        "public_launcher_rng_deviation": "The linked shell defaults to batch 128 and seed 0; this run uses batch 16 and P8 per-batch seed bank 20261024+i to pair initial Gaussian noise. The 100-step sampler/timetable is unchanged.",
        "known_public_launcher_count_caveat": "Linked launcher computes floor(total_samples/batch_size); its shown batch_size=128 with default total_samples=50000 yields 49,920 on one process. This run explicitly generates exactly 50,000 as requested.",
        "fid_result_comparable_to_community_4_5": "protocol-based replication, not exact original run; original FID stats hash and runtime command were not published",
    }
    atomic_json(result_path, result)
    log(f"FID-50K={fid_value:.9f}; generation={generation_seconds:.1f}s; fid={fid_seconds:.1f}s", log_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    args = parser.parse_args()
    if os_environ("CUDA_VISIBLE_DEVICES") != GPU_UUID:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be the explicitly authorized GPU UUID")
    if not REFERENCE.is_file() or not EMA_ROOT.is_dir() or not P8_RESULT.is_file():
        raise FileNotFoundError("required P8 EMA/reference/noise-bank asset missing")
    output = OUT / "evidence"
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        log_path, result_path = output / "smoke.log", output / "smoke_result.json"
    else:
        RUN.mkdir(parents=True, exist_ok=True)
        log_path, result_path = RUN / "run.log", RUN / "result.json"
    if args.mode == "smoke" and result_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path}")
    if args.mode == "formal" and result_path.exists():
        raise FileExistsError(f"formal result already exists: {result_path}")
    if not log_path.exists():
        log_path.write_text("", encoding="utf-8")
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    if args.mode == "smoke":
        smoke(log_path, result_path)
    else:
        formal(log_path, result_path)


def os_environ(name: str) -> str | None:
    import os
    return os.environ.get(name)


if __name__ == "__main__":
    main()
