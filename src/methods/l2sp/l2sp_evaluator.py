#!/usr/bin/env python3
"""Evaluate fixed P13 L2-SP-DeMe merge candidates under P50/P100-corrected."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P13 = ROOT / "deliverables/DEME_L2SP_TRAINING_P13_20261111"
P13_RUN = P13 / "runs"
MERGE_REGISTRY = P13_RUN / "merged_models/merge_registry.json"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
EMA_BASE = P10 / "assets/ema_converted_base"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P11_SAMPLER = P11 / "scripts/run_p11_sampling.py"
EMA_SOURCE = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/ema_diffusers/ddpm_ema_cifar10"
REFERENCE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
SAMPLES = 50_000
BATCH = 16
SEED = 20261024

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
sys.path.insert(0, str(FIXED))

import numpy as np
import torch
from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline
from PIL import Image


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


p11 = import_module("p12_p11_sampler", P11_SAMPLER)
p9 = p11.p9
ev = p11.ev


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def gpu_status() -> dict:
    import subprocess
    row = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID,
         "--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {"uuid": row[0].strip(), "name": row[1].strip(),
            "memory_used_mib": int(row[2]), "memory_free_mib": int(row[3]),
            "utilization_percent": int(row[4])}


def prepare_pipe(protocol: str, checkpoint: Path, device):
    base_pipe = DDPMPipeline.from_pretrained(str(EMA_BASE), local_files_only=True)
    unet = base_pipe.unet
    unet.add_adapters()
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, torch.nn.Module):
        state = state.state_dict()
    loaded = unet.load_state_dict(state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"P13 merged L2-SP checkpoint strict-load failed: {loaded}")
    unet.eval()
    if protocol == "P50":
        scheduler = DDIMScheduler.from_pretrained(str(EMA_BASE), subfolder="scheduler", local_files_only=True)
    elif protocol == "P100_corrected":
        scheduler = DDIMScheduler.from_pretrained(str(EMA_SOURCE), subfolder="scheduler", local_files_only=True)
    else:
        raise ValueError(protocol)
    pipe = DDIMPipeline(unet=unet, scheduler=scheduler).to(device)
    pipe.set_progress_bar_config(disable=True)
    if protocol == "P50":
        pipe.scheduler.set_timesteps(50, device=device)
        timetable = [int(value.item()) for value in pipe.scheduler.timesteps]
        transition_audit = None
    else:
        timetable = p9.install_vainf_schedule(pipe.scheduler, device)
        transition_audit = p9.transition_audit(pipe.scheduler, timetable, 100)
        if len(timetable) != 100 or transition_audit["adjacent_transition_mismatch_count"] != 9:
            raise RuntimeError("P100 schedule is not the frozen P11 endpoint timetable")
        pairs = [
            {"t": timetable[index], "prev_timestep": timetable[index + 1] if index + 1 < len(timetable) else -1}
            for index in range(len(timetable))
        ]
        transition_audit = {
            "source": "P11 corrected adjacent-list DDIM update",
            "pair_count": len(pairs),
            "pairs": pairs,
            "adjacent_transition_mismatch_count": 0,
            "legacy_endpoint_mismatch_count": 9,
            "terminal_alpha_cumprod": "scheduler.final_alpha_cumprod",
        }
    return pipe, timetable, transition_audit


def evaluate(protocol: str, merge_id: str) -> dict:
    if not MERGE_REGISTRY.is_file() or not REFERENCE.is_file():
        raise FileNotFoundError("P13 merge registry or fixed FID reference is missing")
    registry = json.loads(MERGE_REGISTRY.read_text())
    candidate = registry.get("merge_candidates", {}).get(merge_id)
    if candidate is None:
        raise ValueError(f"Unknown or unregistered P13 merge candidate: {merge_id}")
    checkpoint = Path(candidate["model_checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P13 evaluation must expose only the authorized GPU0")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("Unexpected authorized GPU model")
    before = gpu_status()
    if before["memory_free_mib"] < 4000:
        ev.wait_for_memory(4000)
        before = gpu_status()

    task_name = f"l2sp_deme_{merge_id}_{protocol.lower()}_50000_seed20261024"
    out_dir = P13_RUN / "evaluations" / task_name
    sample_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "result.json"
    noise_path = out_dir / "noise_bank_hashes.json"
    progress_path = out_dir / "progress.json"
    log_path = out_dir / "run.log"
    checkpoint_hash = sha256_file(checkpoint)
    if result_path.is_file():
        old = json.loads(result_path.read_text())
        if old.get("status") == "completed" and old.get("model_sha256") == checkpoint_hash:
            print(json.dumps(old, indent=2))
            return old

    device = torch.device("cuda:0")
    pipe, timetable, transition_audit = prepare_pipe(protocol, checkpoint, device)
    scheduler_path = (EMA_BASE / "scheduler_config.json" if protocol == "P50"
                      else EMA_SOURCE / "scheduler/scheduler_config.json")
    scheduler_settings = dict(pipe.scheduler.config)
    hashes = json.loads(noise_path.read_text()).get("noise_sha256_by_batch", {}) if noise_path.exists() else {}
    batches = SAMPLES // BATCH
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    prior_seconds = float(progress.get("generation_seconds_total", 0.0))

    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module
    original_randn = ddim_module.randn_tensor
    started = time.perf_counter()
    try:
        for batch in range(batches):
            first = batch * BATCH
            image_paths = [sample_dir / f"sample_{index:05d}.png" for index in range(first, first + BATCH)]
            marker = sample_dir / f"batch_{batch:05d}.complete"
            if marker.exists() and all(path.is_file() for path in image_paths) and str(batch) in hashes:
                continue
            marker.unlink(missing_ok=True)
            for path in image_paths:
                path.unlink(missing_ok=True)
            captured = []

            def capture_noise(*args, **kwargs):
                value = original_randn(*args, **kwargs)
                captured.append(sha256_bytes(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes()))
                return value

            ddim_module.randn_tensor = capture_noise
            generator = torch.Generator(device=device).manual_seed(SEED + batch)
            if protocol == "P50":
                images = pipe(batch_size=BATCH, num_inference_steps=50, generator=generator,
                              eta=0.0, output_type="pil").images
            else:
                images, _ = p11.corrected_p100_images(pipe, generator)
            ddim_module.randn_tensor = original_randn
            if len(captured) != 1:
                raise RuntimeError(f"Expected one initial noise draw for batch {batch}, got {len(captured)}")
            hashes[str(batch)] = captured[0]
            if len(images) != BATCH:
                raise RuntimeError(f"Expected {BATCH} images, got {len(images)}")
            for image, path in zip(images, image_paths):
                if image.mode != "RGB" or image.size != (32, 32):
                    raise RuntimeError(f"Unexpected generated image format: {image.mode} {image.size}")
                tmp = path.with_suffix(".png.tmp")
                image.save(tmp, format="PNG")
                tmp.replace(path)
            marker.write_text(f"batch={batch} seed={SEED + batch}\n")
            if (batch + 1) % 25 == 0 or batch + 1 == batches:
                elapsed = prior_seconds + time.perf_counter() - started
                progress_path.write_text(json.dumps({"status": "running", "completed_samples": first + BATCH,
                                                    "total_samples": SAMPLES,
                                                    "generation_seconds_total": elapsed}, indent=2) + "\n")
                noise_path.write_text(json.dumps({"noise_sha256_by_batch": hashes}, indent=2) + "\n")
                line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {protocol}: generated {first+BATCH}/{SAMPLES}"
                print(line, flush=True)
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
    finally:
        ddim_module.randn_tensor = original_randn

    generation_seconds = prior_seconds + time.perf_counter() - started
    noise_path.write_text(json.dumps({"noise_sha256_by_batch": hashes}, indent=2) + "\n")
    if len(list(sample_dir.glob("sample_*.png"))) != SAMPLES or len(hashes) != batches:
        raise RuntimeError("P13 evaluation is missing images or initial-noise hashes")
    del pipe
    torch.cuda.empty_cache()
    ev.wait_for_memory(4000)
    fid_start = time.perf_counter()
    with np.load(REFERENCE) as stats:
        fid = ev.fid_for_samples(sample_dir, stats["mu"], stats["sigma"], device)
    fid_seconds = time.perf_counter() - fid_start
    after = gpu_status()

    result = {
        "status": "completed", "task": task_name, "model_kind": "l2sp_deme",
        "training_updates_total": 80000, "updates_per_branch": 20000,
        "anchor_lambda": 1e-6, "protocol": protocol, "samples": SAMPLES,
        "batch_size": BATCH, "seed": SEED,
        "seed_rule": "CUDA generator seed = seed + batch index; matches P10/P11 historical 50K bank",
        "model_checkpoint": str(checkpoint.resolve()), "model_sha256": checkpoint_hash,
        "base_model": str(EMA_BASE.resolve()),
        "base_model_sha256": sha256_file(EMA_BASE / "diffusion_pytorch_model.bin"),
        "training_ema_weights": True,
        "merge_id": merge_id,
        "merge_weights": candidate["weights"],
        "merge_formula": "theta_base + sum_i weight_i * (theta_i - theta_base)",
        "merge_formula_max_abs_error": candidate["merge_formula_max_abs_error"],
        "branch_checkpoint_sha256": registry["branch_checkpoint_sha256"],
        "anchor_reference_logical_sha256": [
            json.loads((P13_RUN / f"formal_l2sp_baseline/branch_{i:02d}/output/anchor_reference.json").read_text())[
                "logical_anchor_sha256"
            ] for i in range(4)
        ],
        "trainer_script_sha256": sha256_file(P13 / "scripts/train_l2sp_deme.py"),
        "merge_script_sha256": sha256_file(P13 / "scripts/merge_l2sp_experts.py"),
        "merge_registry_sha256": sha256_file(MERGE_REGISTRY),
        "sampler_script": str(P11_SAMPLER.resolve()),
        "sampler_script_sha256": sha256_file(P11_SAMPLER),
        "p13_evaluator_script_sha256": sha256_file(Path(__file__).resolve()),
        "scheduler_config": str(scheduler_path.resolve()),
        "scheduler_config_sha256": sha256_file(scheduler_path),
        "scheduler_settings": scheduler_settings, "eta": 0.0,
        "prediction_type": scheduler_settings["prediction_type"],
        "clip_sample": bool(scheduler_settings["clip_sample"]),
        "timesteps": timetable, "timestep_count": len(timetable),
        "transition_audit": transition_audit,
        "fid_reference": str(REFERENCE.resolve()), "fid_reference_sha256": sha256_file(REFERENCE),
        "fid_implementation": "pytorch-fid==0.3.0; InceptionV3 pool3/2048D",
        "samples_dir": str(sample_dir.resolve()), "noise_hashes": str(noise_path.resolve()),
        "noise_hash_count": len(hashes), "all_batch_noise_hashes_recorded": len(hashes) == batches,
        "fid": float(fid), "generation_seconds": generation_seconds,
        "fid_seconds": fid_seconds,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "gpu_before": before, "gpu_after": after,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    progress_path.write_text(json.dumps({"status": "completed", "completed_samples": SAMPLES,
                                         "generation_seconds_total": generation_seconds,
                                         "fid_seconds": fid_seconds}, indent=2) + "\n")
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {protocol}: FID={fid:.9f}; generation={generation_seconds:.2f}s; fid={fid_seconds:.2f}s"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("P50", "P100_corrected"), required=True)
    parser.add_argument("--merge", choices=("equal", "scale_0p5"), required=True)
    args = parser.parse_args()
    evaluate(args.protocol, args.merge)


if __name__ == "__main__":
    main()
