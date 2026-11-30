#!/usr/bin/env python3
"""Run the formal CIFAR-10 DeMe merge search and FID-50K evaluation."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENT = ROOT / "deliverables" / "DEME_REAL_EXPERIMENT_20261022"
FIXED_SOURCE = ROOT / "deliverables" / "P06_20261020_01" / "source" / "patched"
ENV_PYTHON = ROOT / "P06_20261020_01" / "env" / "bin" / "python"
RUN_ROOT = ROOT / "deliverables/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124/runs"
RUN_ROOT = Path(os.environ.get("DEME_RUN_ROOT", str(RUN_ROOT))).resolve()
EVAL_ROOT = RUN_ROOT / "evaluation"
MODEL_DIR = EXPERIMENT / "assets" / "model" / "google-ddpm-cifar10-32-267b167"
REAL_DIR = EXPERIMENT / "assets" / "cifar10" / "cifar10_imagefolder_train"
GPU_UUID = "GPU-3a7025c4-24ad-b208-05dc-1ce06408a8aa"
DDIM_STEPS = 50
SEARCH_SAMPLES = 5000
FINAL_SAMPLES = 50000
SAMPLE_BATCH = 16
FID_BATCH = 32
FID_DIMS = 2048
SEARCH_SEED = 20261023
FINAL_SEED = 20261024

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED_SOURCE) + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ.setdefault("TORCH_HOME", str(RUN_ROOT / "torch_cache"))

import numpy as np
import torch
from diffusers import DDIMPipeline, DDIMScheduler
from PIL import Image
from pytorch_fid import fid_score
from pytorch_fid.inception import InceptionV3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}", flush=True)


def free_memory_mib() -> int:
    value = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(value)


def wait_for_memory(minimum_mib: int) -> None:
    while True:
        free = free_memory_mib()
        if free >= minimum_mib:
            log(f"GPU memory available: free={free} MiB, required={minimum_mib} MiB")
            return
        log(f"waiting for shared GPU memory: free={free} MiB, required={minimum_mib} MiB")
        time.sleep(60)


def branch_checkpoints() -> list[Path]:
    paths = []
    for branch in range(4):
        branch_root = RUN_ROOT / f"branch_{branch:02d}"
        status_path = branch_root / "status.txt"
        if not status_path.is_file() or not status_path.read_text().startswith("COMPLETE "):
            raise RuntimeError(f"Branch {branch} is not complete: {status_path}")
        checkpoint = branch_root / "output" / "checkpoint-20000" / "unet_ema_lora" / "diffusion_pytorch_model.bin"
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(checkpoint)
        paths.append(checkpoint)
    return paths


def candidate_key(weights: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    return tuple(round(float(weight), 8) for weight in weights)


def coarse_candidates() -> list[tuple[str, tuple[float, ...]]]:
    candidates: dict[tuple[float, ...], str] = {}
    for values in itertools.product((0.0, 0.5, 1.0), repeat=4):
        if sum(values) <= 1.0 + 1e-8:
            candidates[candidate_key(values)] = "coarse_simplex_grid_step_0.5"
    candidates[candidate_key((0.25, 0.25, 0.25, 0.25))] = "equal_weight_anchor"
    candidates[candidate_key((0.1, 0.1, 0.2, 0.5))] = "official_repo_example_anchor"
    return [(f"coarse_{index:02d}", weights) for index, weights in enumerate(sorted(candidates))]


def fine_candidates(best_weights: tuple[float, ...]) -> list[tuple[str, tuple[float, ...]]]:
    per_coordinate = []
    for weight in best_weights:
        options = sorted({round(max(0.0, weight - 0.25), 8), round(min(1.0, weight + 0.25), 8)})
        per_coordinate.append(options)
    candidate_set = {
        candidate_key(values)
        for values in itertools.product(*per_coordinate)
        if sum(values) <= 1.0 + 1e-8
    }
    coarse_keys = {candidate_key(weights) for _, weights in coarse_candidates()}
    candidate_set -= coarse_keys
    return [(f"fine_{index:02d}", weights) for index, weights in enumerate(sorted(candidate_set))]


def ensure_reference_stats(device: torch.device) -> tuple[np.ndarray, np.ndarray, Path]:
    stats_path = EVAL_ROOT / "reference" / "cifar10_train_pytorch_fid_v030.npz"
    metadata_path = stats_path.with_suffix(".json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((REAL_DIR / "dataset_manifest.json").read_text())
    image_count = sum(1 for path in REAL_DIR.glob("*.png"))
    if image_count != 50000 or manifest.get("images") != 50000:
        raise RuntimeError(f"Expected 50,000 CIFAR-10 train images; found {image_count}")
    if stats_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("source_sha256") != manifest.get("source_sha256"):
            raise RuntimeError("Cached FID reference statistics do not match the pinned CIFAR-10 source")
        with np.load(stats_path) as values:
            return values["mu"], values["sigma"], stats_path

    wait_for_memory(4000)
    block_index = InceptionV3.BLOCK_INDEX_BY_DIM[FID_DIMS]
    model = InceptionV3([block_index]).to(device)
    log("computing 50K CIFAR-10 training reference statistics with pytorch-fid 0.3.0")
    mean, covariance = fid_score.compute_statistics_of_path(
        str(REAL_DIR), model, FID_BATCH, FID_DIMS, device, num_workers=2
    )
    np.savez_compressed(stats_path, mu=mean, sigma=covariance)
    metadata_path.write_text(
        json.dumps(
            {
                "dataset": manifest["dataset"],
                "revision": manifest["revision"],
                "source_sha256": manifest["source_sha256"],
                "split": "train",
                "images": image_count,
                "implementation": "pytorch-fid==0.3.0, InceptionV3 pool3 (2048D)",
                "batch_size": FID_BATCH,
                "stats_sha256": sha256(stats_path),
            },
            indent=2,
        )
        + "\n"
    )
    del model
    torch.cuda.empty_cache()
    with np.load(stats_path) as values:
        return values["mu"], values["sigma"], stats_path


def fid_for_samples(sample_dir: Path, reference_mean: np.ndarray, reference_cov: np.ndarray, device: torch.device) -> float:
    block_index = InceptionV3.BLOCK_INDEX_BY_DIM[FID_DIMS]
    model = InceptionV3([block_index]).to(device)
    mean, covariance = fid_score.compute_statistics_of_path(
        str(sample_dir), model, FID_BATCH, FID_DIMS, device, num_workers=2
    )
    score = float(fid_score.calculate_frechet_distance(reference_mean, reference_cov, mean, covariance))
    del model
    torch.cuda.empty_cache()
    return score


def make_pipeline(merged_path: Path) -> DDIMPipeline:
    scheduler = DDIMScheduler.from_pretrained(str(MODEL_DIR), subfolder="scheduler")
    merged_model = torch.load(str(merged_path), map_location="cpu")
    return DDIMPipeline(unet=merged_model, scheduler=scheduler)


def generate_samples(
    merged_path: Path,
    sample_dir: Path,
    count: int,
    seed: int,
    device: torch.device,
) -> None:
    sample_dir.mkdir(parents=True, exist_ok=True)
    total_batches = math.ceil(count / SAMPLE_BATCH)
    wait_for_memory(4000)
    pipeline = make_pipeline(merged_path).to(device)
    pipeline.set_progress_bar_config(disable=True)
    for batch_index in range(total_batches):
        start = batch_index * SAMPLE_BATCH
        stop = min(start + SAMPLE_BATCH, count)
        marker = sample_dir / f"batch_{batch_index:05d}.complete"
        output_paths = [sample_dir / f"sample_{index:05d}.png" for index in range(start, stop)]
        if marker.is_file() and all(path.is_file() for path in output_paths):
            continue
        marker.unlink(missing_ok=True)
        for path in output_paths:
            path.unlink(missing_ok=True)
        generator = torch.Generator(device=device).manual_seed(seed + batch_index)
        try:
            output = pipeline(
                batch_size=stop - start,
                num_inference_steps=DDIM_STEPS,
                generator=generator,
                output_type="pil",
            )
        except torch.cuda.OutOfMemoryError:
            del pipeline
            torch.cuda.empty_cache()
            wait_for_memory(4000)
            pipeline = make_pipeline(merged_path).to(device)
            pipeline.set_progress_bar_config(disable=True)
            generator = torch.Generator(device=device).manual_seed(seed + batch_index)
            output = pipeline(
                batch_size=stop - start,
                num_inference_steps=DDIM_STEPS,
                generator=generator,
                output_type="pil",
            )
        for image, path in zip(output.images, output_paths):
            if image.mode != "RGB" or image.size != (32, 32):
                raise RuntimeError(f"Unexpected generated image: mode={image.mode} size={image.size}")
            temporary = path.with_suffix(".png.tmp")
            image.save(temporary, format="PNG")
            temporary.replace(path)
        marker.write_text(f"samples={stop - start} seed={seed + batch_index}\n")
        if (batch_index + 1) % 50 == 0 or batch_index + 1 == total_batches:
            log(f"generated {stop}/{count} images in {sample_dir.name}")
    del pipeline
    torch.cuda.empty_cache()


def merge_candidate(weights: tuple[float, ...], checkpoints: list[Path], merged_dir: Path) -> Path:
    sys.path.insert(0, str(FIXED_SOURCE))
    from merge import learn_addition

    merged_dir.mkdir(parents=True, exist_ok=True)
    learn_addition(str(MODEL_DIR), [str(path) for path in checkpoints], str(merged_dir), weights=weights)
    merged_path = merged_dir / "diffusion_pytorch_model.bin"
    if not merged_path.is_file() or merged_path.stat().st_size == 0:
        raise RuntimeError(f"Fixed DeMe merge produced no weights: {merged_path}")
    return merged_path


def read_result(path: Path) -> dict | None:
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    if result.get("status") != "completed":
        return None
    return result


def evaluate_candidate(
    candidate_id: str,
    weights: tuple[float, ...],
    phase: str,
    checkpoints: list[Path],
    reference_mean: np.ndarray,
    reference_cov: np.ndarray,
    device: torch.device,
) -> dict:
    candidate_dir = EVAL_ROOT / "search" / candidate_id
    result_path = candidate_dir / "result.json"
    previous = read_result(result_path)
    if previous is not None:
        return previous
    candidate_dir.mkdir(parents=True, exist_ok=True)
    merged_path = merge_candidate(weights, checkpoints, candidate_dir / "merge")
    sample_dir = candidate_dir / "samples_5k"
    start_time = time.time()
    generate_samples(merged_path, sample_dir, SEARCH_SAMPLES, SEARCH_SEED, device)
    fid = fid_for_samples(sample_dir, reference_mean, reference_cov, device)
    result = {
        "status": "completed",
        "phase": phase,
        "candidate_id": candidate_id,
        "weights": list(weights),
        "weights_sum": float(sum(weights)),
        "samples": SEARCH_SAMPLES,
        "ddim_steps": DDIM_STEPS,
        "seed": SEARCH_SEED,
        "fid_5k": fid,
        "elapsed_seconds": time.time() - start_time,
        "merged_weights": str(merged_path.resolve()),
        "merged_sha256": sha256(merged_path),
        "samples_dir": str(sample_dir.resolve()),
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    log(f"{candidate_id} weights={weights} FID-5K={fid:.6f}")
    return result


def validate_final_merge(weights: tuple[float, ...], checkpoints: list[Path], merged_path: Path) -> float:
    base_pipeline = DDIMPipeline.from_pretrained(str(MODEL_DIR))
    base_model = base_pipeline.unet
    base_model.add_adapters()
    base_state = base_model.state_dict()
    merged_model = torch.load(str(merged_path), map_location="cpu")
    merged_state = merged_model.state_dict()
    branch_states = [torch.load(str(path), map_location="cpu") for path in checkpoints]
    if set(base_state) != set(merged_state) or any(set(state) != set(base_state) for state in branch_states):
        raise RuntimeError("Merged/base/branch state dictionaries have different parameter keys")
    maximum_error = 0.0
    for key, base_value in base_state.items():
        if base_value.dtype in (torch.int64, torch.uint8):
            expected = base_value
        else:
            expected = base_value.clone()
            for weight, branch_state in zip(weights, branch_states):
                expected.add_((branch_state[key] - base_value) * float(weight))
        observed = merged_state[key]
        if base_value.dtype in (torch.int64, torch.uint8) and not torch.equal(expected, observed):
            raise RuntimeError(f"Merged integer buffer differs at {key}")
        if base_value.dtype not in (torch.int64, torch.uint8):
            error = float((expected - observed).abs().max().item())
            maximum_error = max(maximum_error, error)
            if not torch.allclose(expected, observed, rtol=1e-5, atol=1e-7):
                raise RuntimeError(f"DeMe merge formula mismatch at {key}: max_abs_error={error}")
    return maximum_error


def main() -> None:
    if not ENV_PYTHON.is_file():
        raise FileNotFoundError(ENV_PYTHON)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Evaluation requires exactly the authorized CUDA device")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected CUDA device: {torch.cuda.get_device_name(0)}")
    device = torch.device("cuda:0")
    checkpoints = branch_checkpoints()
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    fixed_hashes = {
        name: sha256(FIXED_SOURCE / name)
        for name in ("train_unconditional_deme.py", "merge.py", "task_vectors.py")
    }
    metadata = {
        "method": "fixed DeMe TaskVector.learn_addition",
        "formula": "theta_0 + sum_i w_i * (theta_i - theta_0)",
        "gpu_uuid": GPU_UUID,
        "gpu_name": torch.cuda.get_device_name(0),
        "ddim_steps": DDIM_STEPS,
        "search_samples_per_candidate": SEARCH_SAMPLES,
        "final_samples": FINAL_SAMPLES,
        "sample_seed_search": SEARCH_SEED,
        "sample_seed_final": FINAL_SEED,
        "reference": str(REAL_DIR.resolve()),
        "fid_implementation": "pytorch-fid==0.3.0, InceptionV3 pool3 (2048D)",
        "coefficient_search": {
            "coarse": "all 4D simplex grid points with step 0.5, w_i >= 0, sum(w_i) <= 1; plus equal-weight and official-code example anchors",
            "fine": "step 0.25 local 4D grid around the best coarse point, restricted to the simplex",
            "paper_grid_note": "The paper specifies variable-step grid search but does not publish CIFAR-10 coefficient bounds or grid values.",
        },
        "fixed_source_sha256": fixed_hashes,
        "branch_checkpoints": [
            {"path": str(path.resolve()), "sha256": sha256(path)} for path in checkpoints
        ],
    }
    metadata_path = EVAL_ROOT / "evaluation_plan.json"
    if metadata_path.is_file() and json.loads(metadata_path.read_text()) != metadata:
        raise RuntimeError("Evaluation plan or branch checkpoint hashes changed; refusing to mix results")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    reference_mean, reference_cov, reference_stats = ensure_reference_stats(device)

    coarse_results = []
    for candidate_id, weights in coarse_candidates():
        coarse_results.append(
            evaluate_candidate(candidate_id, weights, "coarse", checkpoints, reference_mean, reference_cov, device)
        )
    best_coarse = min(coarse_results, key=lambda result: result["fid_5k"])
    best_weights = tuple(float(value) for value in best_coarse["weights"])
    fine_results = []
    for candidate_id, weights in fine_candidates(best_weights):
        fine_results.append(
            evaluate_candidate(candidate_id, weights, "fine", checkpoints, reference_mean, reference_cov, device)
        )
    all_search_results = coarse_results + fine_results
    best = min(all_search_results, key=lambda result: result["fid_5k"])
    selected_weights = tuple(float(value) for value in best["weights"])

    final_merge_path = merge_candidate(selected_weights, checkpoints, EVAL_ROOT / "final_merge")
    formula_error = validate_final_merge(selected_weights, checkpoints, final_merge_path)
    final_sample_dir = EVAL_ROOT / "final_samples_50k"
    generate_samples(final_merge_path, final_sample_dir, FINAL_SAMPLES, FINAL_SEED, device)
    final_fid_path = EVAL_ROOT / "final_fid.json"
    final_result = read_result(final_fid_path)
    if final_result is None:
        final_fid = fid_for_samples(final_sample_dir, reference_mean, reference_cov, device)
        final_result = {
            "status": "completed",
            "fid_50k": final_fid,
            "samples": FINAL_SAMPLES,
            "ddim_steps": DDIM_STEPS,
            "seed": FINAL_SEED,
            "weights": list(selected_weights),
            "selected_candidate_id": best["candidate_id"],
            "selected_candidate_fid_5k": best["fid_5k"],
            "reference_stats": str(reference_stats.resolve()),
            "merged_weights": str(final_merge_path.resolve()),
            "merged_sha256": sha256(final_merge_path),
            "merge_formula_max_abs_error": formula_error,
            "samples_dir": str(final_sample_dir.resolve()),
        }
        final_fid_path.write_text(json.dumps(final_result, indent=2) + "\n")
    summary = {
        "status": "completed",
        "coarse_candidates": len(coarse_results),
        "fine_candidates": len(fine_results),
        "candidate_results": [
            {"candidate_id": item["candidate_id"], "weights": item["weights"], "fid_5k": item["fid_5k"]}
            for item in sorted(all_search_results, key=lambda value: value["fid_5k"])
        ],
        "selected_candidate_id": best["candidate_id"],
        "selected_weights": list(selected_weights),
        "fid_50k": final_result["fid_50k"],
        "merge_formula_max_abs_error": formula_error,
        "final_samples": FINAL_SAMPLES,
        "final_sample_seed": FINAL_SEED,
        "final_weights_path": str(final_merge_path.resolve()),
        "final_weights_sha256": sha256(final_merge_path),
    }
    (EVAL_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
