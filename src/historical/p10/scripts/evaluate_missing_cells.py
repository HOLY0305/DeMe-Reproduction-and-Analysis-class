#!/usr/bin/env python3
"""Evaluate only the four missing P10 equal-merge 50K matrix cells."""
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
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
HUB_BASE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
EMA_BASE = P10 / "assets/ema_converted_base"
EMA_SOURCE = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/ema_diffusers/ddpm_ema_cifar10"
P9_SCRIPT = ROOT / "deliverables/DEME_EMA_100STEP_REPRO_20261108/验收/scripts/run_public_ema_ddim100.py"
P9_RESULT = ROOT / "deliverables/DEME_EMA_100STEP_REPRO_20261108/runs/public_ema_ddim100_paired_50k/result.json"
OLD_FULL_RUN = ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028"
OLD_EQUAL = OLD_FULL_RUN / "evaluation/final_fid.json"
REFERENCE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
COUNT = 50_000
BATCH = 16
SEED = 20261024
EQUAL_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
EMA_BRANCH_ROOT = P10_RUN
NONEMA_BRANCH_ROOT = OLD_FULL_RUN
TASKS = {
    "nonema_raw_p100": ("nonema", "raw", "P100"),
    "nonema_deme_equal_p100": ("nonema", "deme", "P100"),
    "ema_deme_equal_p50": ("ema", "deme", "P50"),
    "ema_deme_equal_p100": ("ema", "deme", "P100"),
}

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["DEME_RUN_ROOT"] = str(P10_RUN)
sys.path.insert(0, str(FIXED))

import numpy as np
import torch
from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline
from PIL import Image


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = load_module("deme_p10_eval_helpers", ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py")
ev.RUN_ROOT = P10_RUN
ev.EVAL_ROOT = P10_RUN / "evaluation"
ev.MODEL_DIR = HUB_BASE
p9 = load_module("deme_p9_public_ddim100", P9_SCRIPT)


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def selected_base_weight_file(base_path: Path) -> Path:
    # P7 recorded that the pinned Hub loader prefers the safetensors export.
    safe = base_path / "diffusion_pytorch_model.safetensors"
    return safe if safe.is_file() else base_path / "diffusion_pytorch_model.bin"


def model_state_sha256(model) -> str:
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(value.dtype).encode("ascii"))
        h.update(json.dumps(list(value.shape)).encode("ascii"))
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def gpu_status() -> dict:
    text = __import__("subprocess").check_output([
        "nvidia-smi", "-i", GPU_UUID,
        "--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True).strip()
    uuid, name, used, free, util = [x.strip() for x in text.split(",")]
    return {"uuid": uuid, "name": name, "memory_used_mib": int(used),
            "memory_free_mib": int(free), "utilization_percent": int(util)}


def log(message: str, path: Path) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def get_branch_checkpoints(base_id: str) -> list[Path]:
    branch_root = EMA_BRANCH_ROOT if base_id == "ema" else NONEMA_BRANCH_ROOT
    checkpoints = []
    for branch in range(4):
        root = branch_root / f"branch_{branch:02d}"
        status = root / "status.txt"
        checkpoint = root / "output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        if not status.is_file() or not status.read_text().startswith("COMPLETE updates=20000 "):
            raise RuntimeError(f"Branch {branch} is not complete for {base_id}: {status}")
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(checkpoint)
        checkpoints.append(checkpoint)
    return checkpoints


def merged_equal(base_id: str, output_dir: Path) -> tuple[Path, float, list[Path]]:
    if base_id == "nonema":
        old = json.loads(OLD_EQUAL.read_text())
        weights = tuple(float(x) for x in old["weights"])
        if weights != EQUAL_WEIGHTS:
            raise RuntimeError(f"Historical non-EMA anchor is not equal allocation: {weights}")
        path = Path(old["merged_weights"])
        if digest_file(path) != old["merged_sha256"]:
            raise RuntimeError("Historical equal merged checkpoint hash does not match its saved result")
        return path, float(old.get("merge_formula_max_abs_error", float("nan"))), get_branch_checkpoints("nonema")

    ev.MODEL_DIR = EMA_BASE
    checkpoints = get_branch_checkpoints("ema")
    merged_dir = output_dir / "merge_equal"
    merged_path = merged_dir / "diffusion_pytorch_model.bin"
    if not merged_path.is_file():
        merged_path = ev.merge_candidate(EQUAL_WEIGHTS, checkpoints, merged_dir)
    formula_error = ev.validate_final_merge(EQUAL_WEIGHTS, checkpoints, merged_path)
    return merged_path, formula_error, checkpoints


def make_pipeline(base_id: str, model_kind: str, protocol: str, merged_path: Path | None, device):
    base_path = HUB_BASE if base_id == "nonema" else EMA_BASE
    if model_kind == "raw":
        source = DDPMPipeline.from_pretrained(str(base_path), local_files_only=True)
        unet = source.unet
    else:
        if merged_path is None:
            raise ValueError("DeMe evaluation requires its merged checkpoint")
        unet = torch.load(str(merged_path), map_location="cpu")
    unet.eval()
    if protocol == "P50":
        scheduler = DDIMScheduler.from_pretrained(str(base_path), subfolder="scheduler", local_files_only=True)
    else:
        scheduler = DDIMScheduler.from_pretrained(str(EMA_SOURCE), subfolder="scheduler", local_files_only=True)
    pipe = DDIMPipeline(unet=unet, scheduler=scheduler).to(device)
    pipe.set_progress_bar_config(disable=True)
    # P9 installs its custom timetable on the scheduler after pipeline creation.
    # Do the same here: constructing DDIMPipeline can reset scheduler runtime state.
    if protocol == "P50":
        pipe.scheduler.set_timesteps(50)
    else:
        timesteps = p9.install_vainf_schedule(pipe.scheduler, device)
        audit = p9.transition_audit(pipe.scheduler, timesteps, 100)
        if len(timesteps) != 100 or audit["adjacent_transition_mismatch_count"] != 9:
            raise RuntimeError("P100 timetable differs from the frozen P9 implementation")
        if pipe.scheduler.num_inference_steps != 100:
            raise RuntimeError("P100 inference step count was not retained by the pipeline scheduler")
    return pipe


def expected_noise_hash(generator, device, ddim_module) -> str:
    noise = ddim_module.randn_tensor(
        (BATCH, 3, 32, 32), generator=generator, device=device, dtype=torch.float32
    )
    return digest_bytes(np.ascontiguousarray(noise.cpu().numpy()).tobytes())


def run_task(task: str) -> dict:
    base_id, model_kind, protocol = TASKS[task]
    output_dir = P10_RUN / "evaluation" / task
    sample_dir = output_dir / "samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    progress_path = output_dir / "progress.json"
    noise_path = output_dir / "noise_bank_hashes.json"
    run_log = output_dir / "run.log"

    base_path = HUB_BASE if base_id == "nonema" else EMA_BASE
    if model_kind == "deme":
        merged_path, merge_formula_error, checkpoints = merged_equal(base_id, output_dir)
    else:
        merged_path, merge_formula_error, checkpoints = None, None, []

    if result_path.is_file():
        old = json.loads(result_path.read_text())
        expected_model = digest_file(merged_path) if merged_path else digest_file(selected_base_weight_file(base_path))
        if old.get("status") == "completed" and old.get("model_sha256") == expected_model:
            print(json.dumps(old, indent=2))
            return old
        raise RuntimeError(f"Existing evaluation result does not match frozen P10 inputs: {result_path}")

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P10 evaluation must expose exactly the authorized GPU0")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("P10 evaluation device is not the authorized V100")
    device = torch.device("cuda:0")
    ev.wait_for_memory(4000)
    before = gpu_status()
    model_load_started = time.perf_counter()
    pipe = make_pipeline(base_id, model_kind, protocol, merged_path, device)
    model_load_seconds = time.perf_counter() - model_load_started
    # Match the P9 fix: initialize the CUDA context/model before resetting peak stats.
    torch.cuda.reset_peak_memory_stats()
    scheduler_settings = dict(pipe.scheduler.config)
    actual_timesteps = [int(t) for t in pipe.scheduler.timesteps]
    if protocol == "P100":
        transition_audit = p9.transition_audit(pipe.scheduler, actual_timesteps, 100)
    else:
        transition_audit = None

    import diffusers.pipelines.ddim.pipeline_ddim as ddim_module
    original_randn = ddim_module.randn_tensor
    noise_hashes = {}
    if noise_path.is_file():
        noise_hashes = json.loads(noise_path.read_text()).get("noise_sha256_by_batch", {})
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {"completed_samples": 0, "generation_seconds_total": 0.0}
    generation_seconds_prior = float(progress.get("generation_seconds_total", progress.get("generation_seconds", 0.0)))
    total_batches = COUNT // BATCH
    started = time.perf_counter()
    ddim_module.randn_tensor = original_randn
    try:
        for batch_index in range(total_batches):
            start = batch_index * BATCH
            images = [sample_dir / f"sample_{i:05d}.png" for i in range(start, start + BATCH)]
            marker = sample_dir / f"batch_{batch_index:05d}.complete"
            if marker.is_file() and all(path.is_file() for path in images):
                if str(batch_index) not in noise_hashes:
                    g = torch.Generator(device=device).manual_seed(SEED + batch_index)
                    noise_hashes[str(batch_index)] = expected_noise_hash(g, device, original_randn)
                continue

            marker.unlink(missing_ok=True)
            for path in images:
                path.unlink(missing_ok=True)
            captured = []
            def capture_randn(*args, **kwargs):
                value = original_randn(*args, **kwargs)
                captured.append(digest_bytes(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes()))
                return value
            ddim_module.randn_tensor = capture_randn

            while True:
                generator = torch.Generator(device=device).manual_seed(SEED + batch_index)
                try:
                    if protocol == "P50":
                        output = pipe(batch_size=BATCH, num_inference_steps=50, generator=generator,
                                      eta=0.0, output_type="pil")
                        batch_images = output.images
                    else:
                        batch_images = p9.public_sample(pipe, generator)
                    break
                except torch.cuda.OutOfMemoryError:
                    log(f"CUDA OOM at batch {batch_index}; release local pipeline and wait; shared jobs untouched.", run_log)
                    captured.clear()
                    del pipe
                    torch.cuda.empty_cache()
                    ev.wait_for_memory(4000)
                    pipe = make_pipeline(base_id, model_kind, protocol, merged_path, device)
                    ddim_module.randn_tensor = capture_randn

            if len(captured) != 1:
                raise RuntimeError(f"Expected one captured initial Gaussian per batch, got {len(captured)}")
            noise_hashes[str(batch_index)] = captured[0]
            for image, path in zip(batch_images, images):
                if image.mode != "RGB" or image.size != (32, 32):
                    raise RuntimeError(f"Unexpected generated sample {path}: {image.mode} {image.size}")
                tmp = path.with_suffix(".png.tmp")
                image.save(tmp, format="PNG")
                tmp.replace(path)
            marker.write_text(f"samples={BATCH} seed={SEED + batch_index}\n")
            if (batch_index + 1) % 100 == 0 or batch_index + 1 == total_batches:
                elapsed = time.perf_counter() - started
                progress = {"status": "running", "completed_samples": start + BATCH,
                            "total_samples": COUNT, "generation_seconds_total": generation_seconds_prior + elapsed,
                            "generation_seconds_this_run": elapsed,
                            "last_completed_batch": batch_index}
                progress_path.write_text(json.dumps(progress, indent=2) + "\n")
                noise_path.write_text(json.dumps({"noise_sha256_by_batch": noise_hashes}, indent=2) + "\n")
                log(f"generated {start + BATCH}/{COUNT} images; batch={batch_index}", run_log)
    finally:
        ddim_module.randn_tensor = original_randn

    generation_seconds = generation_seconds_prior + time.perf_counter() - started
    merged_model_state_sha = model_state_sha256(pipe.unet)
    del pipe
    torch.cuda.empty_cache()
    noise_path.write_text(json.dumps({"noise_sha256_by_batch": noise_hashes}, indent=2) + "\n")
    sample_count = sum(1 for p in sample_dir.glob("sample_*.png"))
    if sample_count != COUNT or len(noise_hashes) != total_batches:
        raise RuntimeError(f"Incomplete P10 evaluation artifacts: images={sample_count}, noise_batches={len(noise_hashes)}")

    with np.load(REFERENCE) as values:
        reference_mean, reference_cov = values["mu"], values["sigma"]
    ev.wait_for_memory(4000)
    fid_started = time.perf_counter()
    try:
        fid = ev.fid_for_samples(sample_dir, reference_mean, reference_cov, device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        ev.wait_for_memory(4000)
        fid = ev.fid_for_samples(sample_dir, reference_mean, reference_cov, device)
    fid_seconds = time.perf_counter() - fid_started
    after = gpu_status()

    if model_kind == "raw":
        model_sha = digest_file(selected_base_weight_file(base_path))
    else:
        model_sha = digest_file(merged_path)
    # The exact per-protocol timetable is deterministic and stored explicitly.
    if protocol == "P50":
        scheduler_config_path = base_path / "scheduler_config.json"
    else:
        scheduler_config_path = EMA_SOURCE / "scheduler/scheduler_config.json"

    result = {
        "status": "completed", "task": task, "base_id": base_id, "model_kind": model_kind,
        "protocol": protocol, "sample_count": COUNT, "batch_size": BATCH, "seed": SEED,
        "seed_rule": "CUDA generator seed = 20261024 + batch_index; shared across P10 cells",
        "merge_weights": list(EQUAL_WEIGHTS) if model_kind == "deme" else None,
        "merge_formula": "theta_base + sum_i 0.25 * (theta_i - theta_base)" if model_kind == "deme" else None,
        "merge_formula_max_abs_error": merge_formula_error,
        "base_model_dir": str(base_path), "base_model_sha256": digest_file(selected_base_weight_file(base_path)),
        "model_checkpoint": str(merged_path) if merged_path else str(selected_base_weight_file(base_path)),
        "model_sha256": model_sha,
        "base_weight_artifacts": {
            p.name: digest_file(p) for p in (base_path / "diffusion_pytorch_model.safetensors", base_path / "diffusion_pytorch_model.bin") if p.is_file()
        },
        "loaded_unet_state_sha256": merged_model_state_sha,
        "evaluation_script_sha256": digest_file(Path(__file__).resolve()),
        "branch_checkpoints": [{"path": str(p), "sha256": digest_file(p)} for p in checkpoints],
        "sampler_source_sha256": digest_file(P9_SCRIPT) if protocol == "P100" else digest_file(ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py"),
        "scheduler_source": str(scheduler_config_path),
        "scheduler_config_sha256": digest_file(scheduler_config_path),
        "scheduler_settings": scheduler_settings,
        "timestep_count": len(actual_timesteps), "timesteps": actual_timesteps,
        "transition_audit": transition_audit,
        "fid_reference": str(REFERENCE), "fid_reference_sha256": digest_file(REFERENCE),
        "fid_impl": "pytorch-fid==0.3.0; InceptionV3 pool3 2048D",
        "samples_dir": str(sample_dir), "noise_hashes": str(noise_path),
        "all_batch_noise_hashes_recorded": len(noise_hashes) == total_batches,
        "fid": fid, "generation_seconds": generation_seconds, "fid_seconds": fid_seconds,
        "model_load_seconds": model_load_seconds,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / (1024**2),
        "gpu_before": before, "gpu_after": after,
        "p100_known_prev_timestep_mismatch_count": transition_audit["adjacent_transition_mismatch_count"] if transition_audit else None,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    progress_path.write_text(json.dumps({"status": "completed", "completed_samples": COUNT,
                                         "generation_seconds_total": generation_seconds, "fid_seconds": fid_seconds}, indent=2) + "\n")
    log(f"FID-50K={fid:.9f}; generation={generation_seconds:.2f}s; fid={fid_seconds:.2f}s", run_log)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    args = parser.parse_args()
    result = run_task(args.task)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
