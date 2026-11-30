#!/usr/bin/env python3
"""Run fixed-bank P11 5K merge-scale and corrected-P100 evaluations."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P11_RUN = ROOT / "deliverables/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124/runs"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
EMA_BASE = P10 / "assets/ema_converted_base"
EMA_SOURCE = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/ema_diffusers/ddpm_ema_cifar10"
P9_SCRIPT = ROOT / "deliverables/DEME_EMA_100STEP_REPRO_20261108/验收/scripts/run_public_ema_ddim100.py"
P9_RESULT = ROOT / "deliverables/DEME_EMA_100STEP_REPRO_20261108/runs/public_ema_ddim100_paired_50k/result.json"
REFERENCE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
GPU_UUID = "GPU-3a7025c4-24ad-b208-05dc-1ce06408a8aa"
BATCH = 16
EXPLORATION_COUNT = 4_992
EXPLORATION_SEED = 20261109
CONFIRMATION_COUNT = 50_000
CONFIRMATION_SEED = 20261024
SCALES = ("scale_s0.25", "transfer_b0_to_b1", "transfer_b0_to_b2", "transfer_b0_to_b3", "transfer_b1_to_b0", "transfer_b1_to_b2", "transfer_b1_to_b3", "transfer_b2_to_b0", "transfer_b2_to_b1", "transfer_b2_to_b3", "transfer_b3_to_b0", "transfer_b3_to_b1", "transfer_b3_to_b2")

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED))

import numpy as np
import torch
from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline
from PIL import Image


def module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = module_from_path(
    "p11_p10_eval_helpers",
    ROOT / "deliverables/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124/验收/scripts/pinned_evaluate_and_merge_gpu4.py",
)
ev.RUN_ROOT = P11_RUN
ev.EVAL_ROOT = P11_RUN / "evaluations"
ev.MODEL_DIR = EMA_BASE
ev.GPU_UUID = GPU_UUID
p9 = module_from_path("p11_p9_sampler", P9_SCRIPT)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def numpy_digest(value: np.ndarray) -> str:
    return digest_bytes(np.ascontiguousarray(value).tobytes())


def gpu_status() -> dict:
    import subprocess
    values = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID,
         "--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {"uuid": values[0].strip(), "name": values[1].strip(),
            "memory_used_mib": int(values[2]), "memory_free_mib": int(values[3]),
            "utilization_percent": int(values[4])}


def ensure_gpu4_exclusive(log_path: Path) -> None:
    """Wait without switching devices if a foreign process appears on physical GPU4."""
    while True:
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", GPU_UUID, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        pids = {int(line.strip()) for line in raw.splitlines() if line.strip().isdigit()}
        foreign = sorted(pids - {os.getpid()})
        if not foreign:
            return
        logger(f"GPU4 occupied by other process(es) {foreign}; pausing this batch on GPU4", log_path)
        time.sleep(30)


def logger(message: str, log_path: Path) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def scale_model_path(scale: str) -> Path:
    registry = json.loads((P11_RUN / "merge_models/merge_registry.json").read_text())
    return Path(registry["ema"][scale]["model_checkpoint"])


def raw_ema_weight_path() -> Path:
    return EMA_BASE / "diffusion_pytorch_model.bin"


def load_pipe(model_kind: str, scale: str | None, protocol: str, device):
    if model_kind == "raw":
        raw = DDPMPipeline.from_pretrained(str(EMA_BASE), local_files_only=True)
        unet = raw.unet
    else:
        if scale is None:
            raise ValueError("scale model requires a scale value")
        unet = torch.load(scale_model_path(scale), map_location="cpu")
    unet.eval()

    if protocol == "P50":
        scheduler = DDIMScheduler.from_pretrained(str(EMA_BASE), subfolder="scheduler", local_files_only=True)
    else:
        scheduler = DDIMScheduler.from_pretrained(str(EMA_SOURCE), subfolder="scheduler", local_files_only=True)
    pipe = DDIMPipeline(unet=unet, scheduler=scheduler).to(device)
    pipe.set_progress_bar_config(disable=True)
    if protocol == "P50":
        pipe.scheduler.set_timesteps(50, device=device)
    else:
        timetable = p9.install_vainf_schedule(pipe.scheduler, device)
        audit = p9.transition_audit(pipe.scheduler, timetable, 100)
        if len(timetable) != 100 or audit["adjacent_transition_mismatch_count"] != 9:
            raise RuntimeError("Legacy P100 schedule no longer matches P9.")
        if pipe.scheduler.num_inference_steps != 100:
            raise RuntimeError("Pipeline construction lost the P100 step count.")
    return pipe


def corrected_ddim_step(scheduler, model_output, timestep, prev_timestep: int, sample):
    """DDIM eta=0 step with the next listed timestep supplied explicitly."""
    t = int(timestep.item()) if torch.is_tensor(timestep) else int(timestep)
    alpha_t = scheduler.alphas_cumprod[t].to(device=sample.device, dtype=sample.dtype)
    if prev_timestep >= 0:
        alpha_prev = scheduler.alphas_cumprod[prev_timestep].to(device=sample.device, dtype=sample.dtype)
    else:
        alpha_prev = scheduler.final_alpha_cumprod.to(device=sample.device, dtype=sample.dtype)
    beta_t = 1 - alpha_t
    config = scheduler.config
    if config.prediction_type == "epsilon":
        pred_original = (sample - beta_t.sqrt() * model_output) / alpha_t.sqrt()
        pred_epsilon = model_output
    elif config.prediction_type == "sample":
        pred_original = model_output
        pred_epsilon = (sample - alpha_t.sqrt() * pred_original) / beta_t.sqrt()
    elif config.prediction_type == "v_prediction":
        pred_original = alpha_t.sqrt() * sample - beta_t.sqrt() * model_output
        pred_epsilon = alpha_t.sqrt() * model_output + beta_t.sqrt() * sample
    else:
        raise ValueError(f"Unsupported prediction_type: {config.prediction_type}")
    if config.thresholding:
        pred_original = scheduler._threshold_sample(pred_original)
    elif config.clip_sample:
        pred_original = pred_original.clamp(-config.clip_sample_range, config.clip_sample_range)
    # Eta is fixed at zero for P11; therefore the variance-noise term is absent.
    direction = (1 - alpha_prev).clamp_min(0).sqrt() * pred_epsilon
    return alpha_prev.sqrt() * pred_original + direction


@torch.inference_mode()
def corrected_p100_images(pipe, generator, *, return_final_tensor=False):
    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module

    unet, scheduler, device = pipe.unet, pipe.scheduler, pipe.device
    shape = (BATCH, unet.config.in_channels, unet.config.sample_size, unet.config.sample_size)
    sample = ddim_module.randn_tensor(shape, generator=generator, device=device, dtype=unet.dtype)
    initial_noise = sample.detach().cpu().numpy()
    steps = [int(x.item()) for x in scheduler.timesteps]
    for index, timestep in enumerate(scheduler.timesteps):
        output = unet(sample, timestep).sample
        prev_t = steps[index + 1] if index + 1 < len(steps) else -1
        sample = corrected_ddim_step(scheduler, output, timestep, prev_t, sample)
    final_tensor = sample.detach().clone()
    image = (sample / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
    images = pipe.numpy_to_pil(image)
    if return_final_tensor:
        return images, initial_noise, final_tensor
    return images, initial_noise


def expected_noise_hash(generator, device):
    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module
    value = ddim_module.randn_tensor((BATCH, 3, 32, 32), generator=generator,
                                     device=device, dtype=torch.float32)
    return numpy_digest(value.detach().cpu().numpy())


def load_reference():
    with np.load(REFERENCE) as data:
        return data["mu"], data["sigma"]


def task_paths(task_name: str):
    root = P11_RUN / "evaluations" / task_name
    return root, root / "samples", root / "result.json", root / "progress.json", root / "noise_bank_hashes.json", root / "run.log"


def run_evaluation(model_kind: str, scale: str | None, protocol: str, count: int, seed: int):
    if count <= 0 or count % BATCH:
        raise ValueError(f"sample count must be a positive multiple of batch={BATCH}")
    if protocol not in ("P50", "P100_legacy", "P100_corrected"):
        raise ValueError(protocol)
    protocol_code = "P50" if protocol == "P50" else "P100"
    if protocol == "P50":
        stem = f"scale_s{scale.replace('.', 'p')}_P50" if model_kind == "scale" else "ema_raw_P50"
    elif protocol == "P100_legacy":
        stem = f"scale_s{scale.replace('.', 'p')}_P100_legacy" if model_kind == "scale" else "ema_raw_P100_legacy"
    else:
        stem = f"scale_s{scale.replace('.', 'p')}_P100_corrected" if model_kind == "scale" else "ema_raw_P100_corrected"
    bank_name = "explore4992_seed20261109" if count == EXPLORATION_COUNT and seed == EXPLORATION_SEED else f"confirm{count}_seed{seed}"
    name = f"{stem}_{bank_name}"
    task_root, sample_dir, result_path, progress_path, noise_path, log_path = task_paths(name)
    task_root.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = raw_ema_weight_path() if model_kind == "raw" else scale_model_path(scale)
    model_hash = digest_file(checkpoint)
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        if (result.get("status") == "completed" and result.get("model_sha256") == model_hash
                and result.get("samples") == count and result.get("seed") == seed
                and result.get("protocol") == protocol):
            return result
        raise RuntimeError(f"Existing P11 result does not match model/config: {result_path}")

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU4 continuation must expose exactly the authorized physical GPU4 as cuda:0.")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("P11 GPU does not match the authorized V100.")
    device = torch.device("cuda:0")
    ensure_gpu4_exclusive(log_path)
    ev.wait_for_memory(4000)
    before = gpu_status()
    if before["uuid"] != GPU_UUID or before["memory_free_mib"] < 4000:
        raise RuntimeError(f"Insufficient authorized GPU memory: {before}")

    start_load = time.perf_counter()
    pipe = load_pipe(model_kind, scale, protocol_code, device)
    model_load_seconds = time.perf_counter() - start_load
    torch.cuda.reset_peak_memory_stats()
    timetable = [int(x.item()) for x in pipe.scheduler.timesteps]
    scheduler_settings = dict(pipe.scheduler.config)
    if protocol_code == "P100":
        legacy_transition_audit = p9.transition_audit(pipe.scheduler, timetable, 100)
        if protocol == "P100_corrected":
            pairs = [{"t": timetable[i], "prev_timestep": timetable[i + 1] if i + 1 < len(timetable) else -1}
                     for i in range(len(timetable))]
            transition_audit = {
                "source": "P11 adjacent-list DDIM update",
                "pair_count": len(pairs),
                "pairs": pairs,
                "adjacent_transition_mismatch_count": 0,
                "terminal_alpha_cumprod": "scheduler.final_alpha_cumprod",
            }
        else:
            transition_audit = legacy_transition_audit
    else:
        legacy_transition_audit = None
        transition_audit = None
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"generation_seconds_total": 0.0}
    prior_generation = float(progress.get("generation_seconds_total", 0.0))
    hashes = json.loads(noise_path.read_text()).get("noise_sha256_by_batch", {}) if noise_path.exists() else {}
    total_batches = count // BATCH
    started = time.perf_counter()
    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module
    original_randn = ddim_module.randn_tensor
    try:
        for batch in range(total_batches):
            if batch % 25 == 0:
                ensure_gpu4_exclusive(log_path)
            first = batch * BATCH
            paths = [sample_dir / f"sample_{i:05d}.png" for i in range(first, first + BATCH)]
            marker = sample_dir / f"batch_{batch:05d}.complete"
            if marker.exists() and all(path.is_file() for path in paths):
                if str(batch) not in hashes:
                    generator = torch.Generator(device=device).manual_seed(seed + batch)
                    hashes[str(batch)] = expected_noise_hash(generator, device)
                continue
            marker.unlink(missing_ok=True)
            for path in paths:
                path.unlink(missing_ok=True)
            captured = []
            def capture_randn(*args, **kwargs):
                value = original_randn(*args, **kwargs)
                captured.append(numpy_digest(value.detach().cpu().numpy()))
                return value
            ddim_module.randn_tensor = capture_randn
            generator = torch.Generator(device=device).manual_seed(seed + batch)
            if protocol == "P50":
                result = pipe(batch_size=BATCH, num_inference_steps=50, generator=generator,
                              eta=0.0, output_type="pil")
                images = result.images
            elif protocol == "P100_legacy":
                images = p9.public_sample(pipe, generator)
            else:
                images, _ = corrected_p100_images(pipe, generator)
            ddim_module.randn_tensor = original_randn
            if len(captured) != 1:
                raise RuntimeError(f"Expected one Gaussian draw for batch {batch}, saw {len(captured)}")
            hashes[str(batch)] = captured[0]
            if len(images) != BATCH:
                raise RuntimeError(f"Expected {BATCH} images, received {len(images)}")
            for image, path in zip(images, paths):
                if image.mode != "RGB" or image.size != (32, 32):
                    raise RuntimeError(f"Unexpected image {path}: {image.mode} {image.size}")
                tmp = path.with_suffix(".png.tmp")
                image.save(tmp, format="PNG")
                tmp.replace(path)
            marker.write_text(f"batch={batch} seed={seed + batch}\n")
            if (batch + 1) % 25 == 0 or batch + 1 == total_batches:
                elapsed = time.perf_counter() - started
                progress_data = {"status": "running", "completed_samples": first + BATCH,
                                 "total_samples": count, "generation_seconds_total": prior_generation + elapsed,
                                 "last_completed_batch": batch}
                progress_path.write_text(json.dumps(progress_data, indent=2) + "\n")
                noise_path.write_text(json.dumps({"noise_sha256_by_batch": hashes}, indent=2) + "\n")
                logger(f"{name}: generated {first + BATCH}/{count}", log_path)
    finally:
        ddim_module.randn_tensor = original_randn
    generation_seconds = prior_generation + time.perf_counter() - started
    noise_path.write_text(json.dumps({"noise_sha256_by_batch": hashes}, indent=2) + "\n")
    sample_count = len(list(sample_dir.glob("sample_*.png")))
    if sample_count != count or len(hashes) != total_batches:
        raise RuntimeError(f"Incomplete result: images={sample_count}, noise batches={len(hashes)}")
    del pipe
    torch.cuda.empty_cache()
    ensure_gpu4_exclusive(log_path)
    ev.wait_for_memory(4000)
    ref_mu, ref_cov = load_reference()
    fid_started = time.perf_counter()
    fid = ev.fid_for_samples(sample_dir, ref_mu, ref_cov, device)
    fid_seconds = time.perf_counter() - fid_started
    after = gpu_status()
    scheduler_config = EMA_SOURCE / "scheduler/scheduler_config.json" if protocol_code == "P100" else EMA_BASE / "scheduler_config.json"
    result = {
        "status": "completed", "task": name, "model_kind": model_kind, "scale": scale,
        "merge_weights": None if model_kind == "raw" else json.loads((P11_RUN / "merge_models/merge_registry.json").read_text())["ema"][scale]["weights"],
        "protocol": protocol, "samples": count, "batch_size": BATCH, "seed": seed,
        "seed_rule": "CUDA generator seed = seed + batch index; independent exploration bank uses seed 20261109",
        "model_checkpoint": str(checkpoint.resolve()), "model_sha256": model_hash,
        "p10_ema_base_sha256": digest_file(EMA_BASE / "diffusion_pytorch_model.bin"),
        "scheduler_config": str(scheduler_config.resolve()), "scheduler_config_sha256": digest_file(scheduler_config),
        "scheduler_settings": scheduler_settings, "eta": 0.0,
        "clip_sample": bool(scheduler_settings["clip_sample"]),
        "prediction_type": scheduler_settings["prediction_type"],
        "sampler_source_sha256": digest_file(P9_SCRIPT) if protocol_code == "P100" else digest_file(ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py"),
        "p11_script_sha256": digest_file(Path(__file__).resolve()),
        "fid_reference": str(REFERENCE), "fid_reference_sha256": digest_file(REFERENCE),
        "fid_implementation": "pytorch-fid==0.3.0; InceptionV3 pool3/2048D",
        "samples_dir": str(sample_dir.resolve()), "noise_hashes": str(noise_path.resolve()),
        "noise_hash_count": len(hashes), "all_batch_noise_hashes_recorded": len(hashes) == total_batches,
        "timesteps": timetable, "timestep_count": len(timetable), "transition_audit": transition_audit,
        "legacy_transition_audit": legacy_transition_audit,
        "fid": fid, "generation_seconds": generation_seconds, "fid_seconds": fid_seconds,
        "model_load_seconds": model_load_seconds,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "gpu_before": before, "gpu_after": after,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    progress_path.write_text(json.dumps({"status": "completed", "completed_samples": count,
                                         "generation_seconds_total": generation_seconds,
                                         "fid_seconds": fid_seconds}, indent=2) + "\n")
    logger(f"{name}: FID={fid:.9f}, generation={generation_seconds:.2f}s, fid={fid_seconds:.2f}s", log_path)
    return result


@torch.inference_mode()
def sampler_probe() -> dict:
    """One fixed-noise EMA Raw batch: reproduce legacy path and compare corrected loop."""
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P11 sampler probe requires only the authorized GPU.")
    ev.wait_for_memory(4000)
    pipe = load_pipe("raw", None, "P100", device)
    zero_model = torch.load(scale_model_path("0.0"), map_location="cpu").eval().to(device)
    probe_gen = torch.Generator(device=device).manual_seed(EXPLORATION_SEED + 100_000)
    probe_x = torch.randn((2, 3, 32, 32), generator=probe_gen, device=device)
    probe_t = torch.tensor([17, 731], dtype=torch.long, device=device)
    raw_probe = pipe.unet(probe_x, probe_t).sample
    zero_probe = zero_model(probe_x, probe_t).sample
    projection_zero_probe = {
        "raw_model_sha256": digest_file(raw_ema_weight_path()),
        "scale_zero_model_sha256": digest_file(scale_model_path("0.0")),
        "input_seed": EXPLORATION_SEED + 100_000,
        "timesteps": [17, 731],
        "max_abs_output_difference": float((raw_probe - zero_probe).abs().max().item()),
        "mean_abs_output_difference": float((raw_probe - zero_probe).abs().mean().item()),
        "allclose_at_1e-7": bool(torch.allclose(raw_probe, zero_probe, rtol=0.0, atol=1e-7)),
    }
    if not projection_zero_probe["allclose_at_1e-7"]:
        raise RuntimeError(f"Scale zero is not functionally equal to the Raw EMA model: {projection_zero_probe}")
    del zero_model, raw_probe, zero_probe, probe_x, probe_t
    torch.cuda.empty_cache()
    from diffusers.pipelines.ddim import pipeline_ddim as ddim_module
    original_randn = ddim_module.randn_tensor
    capture = {}
    def record(*args, **kwargs):
        value = original_randn(*args, **kwargs)
        capture["noise"] = value.detach().clone()
        return value
    ddim_module.randn_tensor = record
    try:
        generator = torch.Generator(device=device).manual_seed(EXPLORATION_SEED)
        legacy_pil = p9.public_sample(pipe, generator)
    finally:
        ddim_module.randn_tensor = original_randn
    initial_noise = capture["noise"]
    legacy = initial_noise.clone()
    scheduler = pipe.scheduler
    steps = [int(x.item()) for x in scheduler.timesteps]
    diffs = []
    transitions = []
    with torch.inference_mode():
        for index, timestep in enumerate(scheduler.timesteps):
            output = pipe.unet(legacy, timestep).sample
            prev_legacy = scheduler.step(
                output, timestep, legacy, eta=0.0, use_clipped_model_output=None, generator=None
            ).prev_sample
            next_t = steps[index + 1] if index + 1 < len(steps) else -1
            prev_correct = corrected_ddim_step(scheduler, output, timestep, next_t, legacy)
            if not torch.isfinite(prev_legacy).all() or not torch.isfinite(prev_correct).all():
                raise RuntimeError(f"Nonfinite sampler probe output at step {index}")
            diffs.append({
                "index": index, "t": steps[index], "legacy_prev": steps[index] - 10,
                "corrected_prev": next_t,
                "mean_abs_step_output_difference": float((prev_legacy - prev_correct).abs().mean().item()),
                "max_abs_step_output_difference": float((prev_legacy - prev_correct).abs().max().item()),
            })
            transitions.append({"t": steps[index], "prev_t": next_t})
            legacy = prev_legacy
    corrected = initial_noise.clone()
    with torch.inference_mode():
        for index, timestep in enumerate(scheduler.timesteps):
            output = pipe.unet(corrected, timestep).sample
            next_t = steps[index + 1] if index + 1 < len(steps) else -1
            corrected = corrected_ddim_step(scheduler, output, timestep, next_t, corrected)
    legacy_float = legacy.detach().cpu()
    corrected_float = corrected.detach().cpu()
    legacy_uint8 = np.stack([np.asarray(x, dtype=np.uint8) for x in legacy_pil])
    reproduced_legacy_pil = pipe.numpy_to_pil((legacy_float.to(device) / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy())
    reproduced_legacy_uint8 = np.stack([np.asarray(x, dtype=np.uint8) for x in reproduced_legacy_pil])
    corrected_pil = pipe.numpy_to_pil((corrected / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy())
    corrected_uint8 = np.stack([np.asarray(x, dtype=np.uint8) for x in corrected_pil])
    pixel_diff = np.abs(legacy_uint8.astype(np.int16) - corrected_uint8.astype(np.int16))
    result = {
        "task": "P100 legacy-vs-corrected numerical probe",
        "scale_zero_vs_raw_ema_functional_probe": projection_zero_probe,
        "seed": EXPLORATION_SEED, "batch_size": BATCH,
        "noise_sha256": numpy_digest(initial_noise.cpu().numpy()),
        "p9_source_sha256": digest_file(P9_SCRIPT),
        "p11_script_sha256": digest_file(Path(__file__).resolve()),
        "timesteps": steps, "transition_count": len(transitions),
        "corrected_transition_mismatch_count": sum(
            transitions[i]["prev_t"] != (steps[i + 1] if i + 1 < len(steps) else -1)
            for i in range(len(steps))
        ),
        "legacy_mismatch_count": p9.transition_audit(scheduler, steps, 100)["adjacent_transition_mismatch_count"],
        "first_divergent_transitions": [x for x in diffs if x["index"] in [5,16,27,38,49,60,71,82,93]],
        "all_step_differences": diffs,
        "legacy_vs_corrected_final_latent_mean_abs": float((legacy_float - corrected_float).abs().mean().item()),
        "legacy_vs_corrected_final_latent_max_abs": float((legacy_float - corrected_float).abs().max().item()),
        "legacy_vs_corrected_uint8_mean_abs": float(pixel_diff.mean()),
        "legacy_vs_corrected_uint8_max_abs": int(pixel_diff.max()),
        "fraction_of_uint8_values_changed": float(np.count_nonzero(pixel_diff) / pixel_diff.size),
        "local_legacy_loop_matches_P9_public_sample": bool(np.array_equal(legacy_uint8, reproduced_legacy_uint8)),
        "all_finite": bool(torch.isfinite(legacy_float).all() and torch.isfinite(corrected_float).all()),
        "raw_model_hash_before_after": digest_file(raw_ema_weight_path()),
        "gpu": gpu_status(),
    }
    del pipe
    torch.cuda.empty_cache()
    out = P11_RUN / "sampler_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    evp = sub.add_parser("evaluate")
    evp.add_argument("--model-kind", choices=["raw", "scale"], required=True)
    evp.add_argument("--scale", choices=SCALES)
    evp.add_argument("--protocol", choices=["P50", "P100_legacy", "P100_corrected"], required=True)
    evp.add_argument("--count", type=int, default=EXPLORATION_COUNT)
    evp.add_argument("--seed", type=int, default=EXPLORATION_SEED)
    sub.add_parser("probe")
    args = parser.parse_args()
    if args.command == "probe":
        print(json.dumps(sampler_probe(), indent=2))
        return
    if args.model_kind == "scale" and args.scale is None:
        parser.error("--scale is required for a scale model")
    if args.model_kind == "raw" and args.scale is not None:
        parser.error("--scale is only valid with --model-kind scale")
    print(json.dumps(run_evaluation(args.model_kind, args.scale, args.protocol, args.count, args.seed), indent=2))


if __name__ == "__main__":
    main()
