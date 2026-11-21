#!/usr/bin/env python3
"""Analyze fixed-model FID sampling uncertainty from existing paired PNGs."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
RUN_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = RUN_ROOT / "evaluation"
BASE = EVAL_ROOT / "horizon_sensitivity_20261023"
FEATURE_PATH = BASE / "paired_inception_pool3_seed20261026.npz"
OUTPUT_PATH = EVAL_ROOT / "paired_fid_sampling_uncertainty.json"
TORCH_HOME = RUN_ROOT / "torch_cache"
LOCAL_REF = EVAL_ROOT / "reference" / "cifar10_train_pytorch_fid_v030.npz"
OFFICIAL_REF = EVAL_ROOT / "reference" / "deme_repo_cifar10_fid.npz"
SAMPLE_DIRS = {
    "equal_10k": BASE / "equal_10k" / "samples_50k_seed20261026",
    "skew_b2_plus2k_b0_minus2k": BASE / "branch2_plus2k_branch0_minus2k" / "samples_50k_seed20261026",
}
SAVED_FIDS = {
    "equal_10k": 10.521879858449893,
    "skew_b2_plus2k_b0_minus2k": 10.470780780702398,
}

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

import numpy as np
import torch
from scipy.linalg import eigh
from pytorch_fid import fid_score
from pytorch_fid.inception import InceptionV3


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def list_pngs(directory: Path) -> list[str]:
    names = sorted(path.name for path in directory.glob("sample_*.png"))
    if len(names) != 50000:
        raise RuntimeError(f"Expected 50000 samples in {directory}, found {len(names)}")
    if names[0] != "sample_00000.png" or names[-1] != "sample_49999.png":
        raise RuntimeError(f"Unexpected sample filename range in {directory}")
    markers = len(list(directory.glob("batch_*.complete")))
    if markers != 3125:
        raise RuntimeError(f"Expected 3125 batch markers in {directory}, found {markers}")
    return names


def extract_features() -> dict[str, np.ndarray]:
    files_by_name = {name: list_pngs(path) for name, path in SAMPLE_DIRS.items()}
    first_names = next(iter(files_by_name.values()))
    if any(names != first_names for names in files_by_name.values()):
        raise RuntimeError("Sample names/order differ; paired bootstrap is not valid")

    if FEATURE_PATH.is_file():
        log(f"Loading cached feature file {FEATURE_PATH}")
        archive = np.load(FEATURE_PATH)
        return {name: archive[name] for name in SAMPLE_DIRS}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing an unplanned CPU extraction")
    free, total = torch.cuda.mem_get_info(0)
    log(f"Authorized GPU memory before extraction: free={free // 2**20} MiB, total={total // 2**20} MiB")
    if free < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB is free on the authorized GPU; defer extraction")

    device = torch.device("cuda:0")
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device)
    model.eval()
    result: dict[str, np.ndarray] = {}
    for name, directory in SAMPLE_DIRS.items():
        files = [str(directory / fname) for fname in files_by_name[name]]
        log(f"Extracting 2048D pool3 from existing images: {name}")
        result[name] = fid_score.get_activations(
            files, model, batch_size=8, dims=2048, device=device, num_workers=2
        ).astype(np.float32)
        log(f"Feature shape for {name}: {result[name].shape}")
    del model
    torch.cuda.empty_cache()
    np.savez(FEATURE_PATH, **result)
    log(f"Saved features to {FEATURE_PATH} ({FEATURE_PATH.stat().st_size} bytes)")
    return result


def fid_with_symmetric_eigh(
    mu_real: np.ndarray,
    cov_real_sqrt: np.ndarray,
    trace_real: float,
    features: np.ndarray,
    counts: np.ndarray | None = None,
) -> float:
    n = len(features)
    if counts is None:
        mu_gen = features.mean(axis=0, dtype=np.float64)
        centered = features.astype(np.float64) - mu_gen
        cov_gen = centered.T @ centered / (n - 1)
    else:
        weighted_sum = counts @ features
        mu_gen = weighted_sum / n
        weighted_features = features * counts[:, None]
        second_moment = features.T @ weighted_features
        cov_gen = (second_moment - np.outer(weighted_sum, weighted_sum) / n) / (n - 1)
    cov_gen = (cov_gen + cov_gen.T) * 0.5
    middle = cov_real_sqrt @ cov_gen @ cov_real_sqrt
    middle = (middle + middle.T) * 0.5
    eigenvalues = eigh(middle, eigvals_only=True, check_finite=False, driver="evd")
    min_eigen = float(eigenvalues[0])
    if min_eigen < -1e-5:
        raise RuntimeError(f"FID covariance product has materially negative eigenvalue {min_eigen}")
    trace_root = np.sqrt(np.maximum(eigenvalues, 0)).sum()
    return float(
        np.sum((mu_real - mu_gen) ** 2)
        + trace_real
        + np.trace(cov_gen)
        - 2 * trace_root
    )


def prepare_real_reference(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    ref = np.load(path)
    mu = np.asarray(ref["mu"], dtype=np.float64)
    cov = np.asarray(ref["sigma"], dtype=np.float64)
    cov = (cov + cov.T) * 0.5
    evals, evecs = eigh(cov, check_finite=False, driver="evd")
    if evals[0] < -1e-6:
        raise RuntimeError(f"Reference covariance is not PSD: min eigenvalue={evals[0]}")
    root = (evecs * np.sqrt(np.maximum(evals, 0))[None, :]) @ evecs.T
    return mu, root, float(np.trace(cov))


def main() -> None:
    names_by_candidate = {key: list_pngs(path) for key, path in SAMPLE_DIRS.items()}
    if len(set(tuple(names) for names in names_by_candidate.values())) != 1:
        raise RuntimeError("Cannot establish sample-index correspondence")

    feats = extract_features()
    ref_mu, ref_cov = np.load(LOCAL_REF)["mu"], np.load(LOCAL_REF)["sigma"]
    local_scores = {
        name: float(fid_score.calculate_frechet_distance(
            np.asarray(feats[name], dtype=np.float64).mean(axis=0),
            np.asarray(feats[name], dtype=np.float64).T
            @ np.asarray(feats[name], dtype=np.float64)
            / (len(feats[name]) - 1)
            - np.outer(np.asarray(feats[name], dtype=np.float64).mean(axis=0), np.asarray(feats[name], dtype=np.float64).mean(axis=0))
            * len(feats[name]) / (len(feats[name]) - 1),
            ref_mu,
            ref_cov,
        ))
        for name in SAMPLE_DIRS
    }
    for name, score in local_scores.items():
        log(f"Recomputed local-reference FID {name}: {score:.9f} (saved {SAVED_FIDS[name]:.9f})")
        if abs(score - SAVED_FIDS[name]) > 0.03:
            raise RuntimeError(f"Feature reconstruction differs from saved FID for {name}: {score}")

    local_mu, local_root, local_trace = prepare_real_reference(LOCAL_REF)
    point_eigh = {
        name: fid_with_symmetric_eigh(local_mu, local_root, local_trace, feats[name])
        for name in SAMPLE_DIRS
    }
    official_scores = None
    if OFFICIAL_REF.is_file():
        official_mu, official_root, official_trace = prepare_real_reference(OFFICIAL_REF)
        official_scores = {
            name: fid_with_symmetric_eigh(official_mu, official_root, official_trace, feats[name])
            for name in SAMPLE_DIRS
        }

    reps = 200
    rng = np.random.default_rng(20261024)
    keys = list(SAMPLE_DIRS)
    deltas = np.empty(reps, dtype=np.float64)
    boot_fids = {name: np.empty(reps, dtype=np.float64) for name in keys}
    n = len(feats[keys[0]])
    log(f"Starting paired bootstrap with B={reps}, n={n}; local reference stats fixed")
    for b in range(reps):
        indices = rng.integers(0, n, size=n, dtype=np.int32)
        counts = np.bincount(indices, minlength=n).astype(np.float64)
        for name in keys:
            boot_fids[name][b] = fid_with_symmetric_eigh(
                local_mu, local_root, local_trace, feats[name], counts=counts
            )
        deltas[b] = boot_fids[keys[1]][b] - boot_fids[keys[0]][b]
        if (b + 1) % 10 == 0 or b + 1 == reps:
            log(f"Completed paired bootstrap {b + 1}/{reps}")

    q025, q975 = np.percentile(deltas, [2.5, 97.5])
    result = {
        "analysis": "paired nonparametric bootstrap over existing generated-image indices",
        "seed_pairing_verified": True,
        "pairing_basis": {
            "same_sorted_sample_filenames": True,
            "same_sample_count": n,
            "same_sample_seed": 20261026,
            "same_batch_size": 16,
            "batch_seed_rule": "seed + batch_index",
            "ddim_eta": 0.0,
            "ddim_eta_zero_draws_no_step_noise": True,
        },
        "sampling_uncertainty_scope": "conditional on these two fixed merged models and the fixed local CIFAR-10 reference statistics; does not include training-seed or reference-sample uncertainty",
        "feature_extractor": "pytorch-fid==0.3.0 InceptionV3 pool3 2048D, extracted from the already saved RGB PNGs",
        "features_path": str(FEATURE_PATH.resolve()),
        "features_sha256": sha256(FEATURE_PATH),
        "local_reference_path": str(LOCAL_REF.resolve()),
        "local_reference_sha256": sha256(LOCAL_REF),
        "n_images_per_model": n,
        "saved_point_fid_local_reference": SAVED_FIDS,
        "recomputed_point_fid_local_reference_scipy": local_scores,
        "point_fid_symmetric_eigh_local_reference": point_eigh,
        "point_delta_skew_minus_equal_local_reference": point_eigh[keys[1]] - point_eigh[keys[0]],
        "bootstrap_replicates": reps,
        "bootstrap_seed": 20261024,
        "bootstrap_delta_skew_minus_equal_mean": float(deltas.mean()),
        "bootstrap_delta_skew_minus_equal_se": float(deltas.std(ddof=1)),
        "bootstrap_delta_skew_minus_equal_95_percentile_ci": [float(q025), float(q975)],
        "bootstrap_fraction_delta_below_zero_not_a_p_value": float(np.mean(deltas < 0)),
        "bootstrap_mean_fid_equal": float(boot_fids[keys[0]].mean()),
        "bootstrap_mean_fid_skew": float(boot_fids[keys[1]].mean()),
        "official_deme_reference_fid_from_same_features": official_scores,
        "official_reference_path": str(OFFICIAL_REF.resolve()) if OFFICIAL_REF.is_file() else None,
        "bootstrap_delta_samples_first_20": deltas[:20].tolist(),
    }
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    log(f"Wrote {OUTPUT_PATH}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
