#!/usr/bin/env python3
"""Paired finite-sample bootstrap for the four completed DeMe FID-50K arms.

Extracts the exact pytorch-fid Inception activations from existing PNGs, then
resamples the same image indices across arms. It does not generate images.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np


RUN_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = EVAL_DIR / "paired_fid_bootstrap_50k_seed20261401"
BASE = RUN_ROOT.parents[2]
FORMAL_EVALUATOR = BASE / "runs" / "formal_baseline_20261022" / "evaluate_and_merge.py"
ARMS = ("equal", "fixed_skew", "local_loss", "merge_aware")
SAMPLE_SEED = 20261401
SAMPLE_COUNT = 50000
SAMPLE_BATCH = 16
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20262710
MIN_FREE_MIB = 4000


def load_formal_evaluator():
    spec = importlib.util.spec_from_file_location("deme_formal_fid", FORMAL_EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the existing formal FID implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_npy_atomic(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def verify_inputs(run_root: Path):
    records = {}
    image_lists = {}
    marker_count = math.ceil(SAMPLE_COUNT / SAMPLE_BATCH)
    for arm in ARMS:
        arm_root = run_root / "arms" / arm
        result_path = arm_root / "evaluation" / "fid_50k.json"
        result = json.loads(result_path.read_text())
        if result.get("status") != "completed" or result.get("samples") != SAMPLE_COUNT:
            raise RuntimeError("Incomplete FID-50K record for " + arm)
        if result.get("sample_seed") != SAMPLE_SEED or result.get("ddim_steps") != 50:
            raise RuntimeError("Sampling protocol mismatch for " + arm)
        if result.get("gpu_uuid") != "GPU-a413347d-e341-ea31-7b08-2edac0221c5b":
            raise RuntimeError("Unexpected GPU recorded for " + arm)
        image_dir = arm_root / "evaluation" / ("samples_50k_seed%d" % SAMPLE_SEED)
        files = sorted(image_dir.glob("sample_*.png"))
        if len(files) != SAMPLE_COUNT:
            raise RuntimeError("Expected 50,000 saved images for " + arm)
        records[arm] = result
        image_lists[arm] = files

    ref_paths = {record["reference_stats"] for record in records.values()}
    if len(ref_paths) != 1:
        raise RuntimeError("Arms use different FID reference statistics")
    for arm in ARMS[1:]:
        if [p.name for p in image_lists[arm]] != [p.name for p in image_lists["equal"]]:
            raise RuntimeError("Sample indices do not match for " + arm)

    marker_root = run_root / "arms" / "equal" / "evaluation" / ("samples_50k_seed%d" % SAMPLE_SEED)
    for batch_index in range(marker_count):
        marker_name = "batch_%05d.complete" % batch_index
        expected = (marker_root / marker_name).read_text()
        for arm in ARMS[1:]:
            marker = run_root / "arms" / arm / "evaluation" / ("samples_50k_seed%d" % SAMPLE_SEED) / marker_name
            if marker.read_text() != expected:
                raise RuntimeError("Paired RNG batch marker mismatch: %s / %s" % (arm, marker_name))
    return records, image_lists, next(iter(ref_paths))


def extract_features(module, records, image_lists, out_dir: Path):
    import torch

    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected the single authorized CUDA device")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("Unexpected CUDA device: " + torch.cuda.get_device_name(0))
    module.wait_for_memory(MIN_FREE_MIB)

    block = module.InceptionV3.BLOCK_INDEX_BY_DIM[module.FID_DIMS]
    model = module.InceptionV3([block]).to(device)
    model.eval()
    metadata = {}
    for arm in ARMS:
        feature_path = out_dir / ("features_%s.npy" % arm)
        if feature_path.exists():
            features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
            if features.shape != (SAMPLE_COUNT, module.FID_DIMS) or features.dtype != np.float32:
                raise RuntimeError("Invalid cached features: " + str(feature_path))
            print("using cached features", arm, flush=True)
        else:
            print("extracting exact pytorch-fid activations", arm, flush=True)
            generated = module.fid_score.get_activations(
                image_lists[arm], model,
                batch_size=module.FID_BATCH,
                dims=module.FID_DIMS,
                device=device,
                num_workers=2,
            )
            features = np.asarray(generated, dtype=np.float32)
            save_npy_atomic(feature_path, features)
            del generated
            del features
            gc.collect()
            features = np.load(feature_path, mmap_mode="r", allow_pickle=False)

        # Verify that cached float32 activations reproduce the logged FID.
        activations = np.asarray(features, dtype=np.float64)
        mean = np.mean(activations, axis=0)
        covariance = np.cov(activations, rowvar=False)
        with np.load(records[arm]["reference_stats"]) as ref:
            fid = module.fid_score.calculate_frechet_distance(
                ref["mu"], ref["sigma"], mean, covariance
            )
        target = float(records[arm]["fid_50k"])
        error = float(fid - target)
        print("verified", arm, "fid=%.12f" % fid, "saved=%.12f" % target,
              "delta=%.3g" % error, flush=True)
        if abs(error) > 1e-3:
            raise RuntimeError("Recomputed FID does not match saved FID for " + arm)
        metadata[arm] = {
            "feature_path": str(feature_path.resolve()),
            "feature_sha256": sha256(feature_path),
            "shape": list(features.shape),
            "dtype": str(features.dtype),
            "recomputed_fid_50k": float(fid),
            "saved_fid_50k": target,
            "fid_recompute_error": error,
        }
        del activations, mean, covariance, features
        gc.collect()

    del model
    torch.cuda.empty_cache()
    return metadata


def bootstrap_weights(path: Path, reps: int, n: int, seed: int) -> np.ndarray:
    if path.exists():
        weights = np.load(path, mmap_mode="r", allow_pickle=False)
        if weights.shape != (reps, n) or weights.dtype != np.int32:
            raise RuntimeError("Invalid saved bootstrap weights")
        return weights
    rng = np.random.default_rng(seed)
    weights = np.empty((reps, n), dtype=np.int32)
    for b in range(reps):
        selected = rng.integers(0, n, size=n, dtype=np.int32)
        weights[b] = np.bincount(selected, minlength=n).astype(np.int32)
        if (b + 1) % 100 == 0:
            print("prepared paired bootstrap weights", b + 1, "/", reps, flush=True)
    save_npy_atomic(path, weights)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def fid_from_torch(mean, covariance, real_mean, real_covariance, real_covariance_sqrt, torch):
    product = real_covariance_sqrt @ covariance @ real_covariance_sqrt
    product = (product + product.T) * 0.5
    eigenvalues = torch.linalg.eigvalsh(product).clamp_min(0)
    trace_root = torch.sqrt(eigenvalues).sum()
    delta = mean - real_mean
    return (delta @ delta + torch.trace(real_covariance) + torch.trace(covariance) - 2.0 * trace_root)


def run_bootstrap(feature_meta, records, reference_path: str, out_dir: Path, reps: int):
    import torch

    device = torch.device("cuda:0")
    n = SAMPLE_COUNT
    weights_path = out_dir / ("paired_weights_n%d_b%d_seed%d.npy" % (n, reps, BOOTSTRAP_SEED))
    weights = bootstrap_weights(weights_path, reps, n, BOOTSTRAP_SEED)
    draws_path = out_dir / ("paired_fid_draws_n%d_b%d_seed%d.npy" % (n, reps, BOOTSTRAP_SEED))
    if draws_path.exists():
        draws = np.load(draws_path, allow_pickle=False)
        if draws.shape != (reps, len(ARMS)):
            raise RuntimeError("Invalid partial bootstrap output")
    else:
        draws = np.full((reps, len(ARMS)), np.nan, dtype=np.float64)
        save_npy_atomic(draws_path, draws)

    with np.load(reference_path) as ref:
        real_mean = torch.as_tensor(ref["mu"], dtype=torch.float64, device=device)
        real_covariance = torch.as_tensor(ref["sigma"], dtype=torch.float64, device=device)
    eig, vec = torch.linalg.eigh(real_covariance)
    real_covariance_sqrt = (vec * eig.clamp_min(0).sqrt().unsqueeze(0)) @ vec.T
    torch.cuda.synchronize()

    for arm_index, arm in enumerate(ARMS):
        if np.isfinite(draws[:, arm_index]).all():
            print("bootstrap already complete", arm, flush=True)
            continue
        module_path = Path(feature_meta[arm]["feature_path"])
        feature_map = np.load(module_path, mmap_mode="r", allow_pickle=False)
        host_features = np.array(feature_map, dtype=np.float32, copy=True)
        x = torch.as_tensor(host_features, device=device, dtype=torch.float64)
        del host_features, feature_map
        global_mean = x.mean(dim=0)
        centered = x - global_mean
        del x
        torch.cuda.empty_cache()
        denominator = float(n - 1)
        full_covariance = centered.T @ centered / denominator
        torch_point = float(fid_from_torch(
            global_mean, full_covariance, real_mean, real_covariance,
            real_covariance_sqrt, torch
        ).item())
        reference_point = float(records[arm]["fid_50k"])
        point_error = torch_point - reference_point
        print("torch FID calibration", arm, "fid=%.12f" % torch_point,
              "saved=%.12f" % reference_point, "delta=%.3g" % point_error, flush=True)
        if abs(point_error) > 1e-3:
            raise RuntimeError("Bootstrap FID implementation does not match saved FID for " + arm)
        del full_covariance

        for b in range(reps):
            if np.isfinite(draws[b, arm_index]):
                continue
            sample_weights = torch.tensor(np.asarray(weights[b]), dtype=torch.float64, device=device)
            weighted = centered * sample_weights[:, None]
            sum_centered = weighted.sum(dim=0)
            scatter = centered.T @ weighted - torch.outer(sum_centered, sum_centered) / float(n)
            covariance = scatter / denominator
            mean = global_mean + sum_centered / float(n)
            value = fid_from_torch(mean, covariance, real_mean, real_covariance, real_covariance_sqrt, torch)
            draws[b, arm_index] = float(value.item())
            if (b + 1) % 50 == 0:
                save_npy_atomic(draws_path, draws)
                print("bootstrap", arm, b + 1, "/", reps, flush=True)

        save_npy_atomic(draws_path, draws)
        del centered, global_mean, weighted, sum_centered, scatter, covariance, mean
        gc.collect()
        torch.cuda.empty_cache()

    if not np.isfinite(draws).all():
        raise RuntimeError("Bootstrap draws incomplete")

    point_fids = {arm: float(records[arm]["fid_50k"]) for arm in ARMS}
    contrasts = {}
    for arm in ARMS[1:]:
        difference = draws[:, ARMS.index(arm)] - draws[:, 0]
        contrasts[arm + "_minus_equal"] = {
            "point_difference": point_fids[arm] - point_fids["equal"],
            "bootstrap_mean": float(np.mean(difference)),
            "bootstrap_se": float(np.std(difference, ddof=1)),
            "percentile_95_ci": [float(x) for x in np.percentile(difference, [2.5, 97.5])],
            "bootstrap_probability_difference_below_zero": float(np.mean(difference < 0)),
        }

    result = {
        "status": "completed",
        "method": "paired nonparametric bootstrap of image indices; same multinomial counts applied to all arms",
        "sample_count_per_arm": n,
        "bootstrap_replicates": reps,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "sample_seed": SAMPLE_SEED,
        "ddim_steps": 50,
        "fid_dims": 2048,
        "fid_batch_size": 32,
        "reference_stats": reference_path,
        "reference_stats_resampled": False,
        "training_seed_resampled": False,
        "point_fids": point_fids,
        "contrasts_vs_equal": contrasts,
        "features": feature_meta,
        "interpretation_limit": "Intervals quantify finite-sample variation conditional on the four fixed trained models and the fixed CIFAR-10 reference statistics; they do not quantify training-seed variability.",
    }
    result_path = out_dir / "paired_fid_bootstrap_results.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print("saved", result_path, flush=True)
    print(json.dumps({"point_fids": point_fids, "contrasts_vs_equal": contrasts}, indent=2), flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=BOOTSTRAP_REPS)
    args = parser.parse_args()
    if args.reps < 100:
        raise ValueError("Use at least 100 paired resamples for percentile intervals")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    module = load_formal_evaluator()
    records, image_lists, reference_path = verify_inputs(RUN_ROOT)
    print("verified all arms, 50K samples, matched filenames and batch RNG markers", flush=True)
    metadata = extract_features(module, records, image_lists, OUT_DIR)
    manifest = {
        "sample_seed": SAMPLE_SEED,
        "sample_count": SAMPLE_COUNT,
        "arms": metadata,
    }
    (OUT_DIR / "feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    run_bootstrap(metadata, records, reference_path, OUT_DIR, args.reps)


if __name__ == "__main__":
    main()
