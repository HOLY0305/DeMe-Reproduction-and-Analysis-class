#!/usr/bin/env python3
"""Compare Equal-14K and the online Merge-aware allocation at 56K total updates.

The Merge-aware 10K sample bank is reused from its existing 50K bank. Only the
Equal-14K model is sampled. Both use the same seed and fixed FID reference.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np

RUN_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = RUN_ROOT / "evaluation"
OUT = EVAL_ROOT / "update_matched_56k_20261028"
FORMAL_EVALUATOR = RUN_ROOT.parents[2] / "runs" / "formal_baseline_20261022" / "evaluate_and_merge.py"
SEED = 20261401
N = 10_000
BATCH = 16
WEIGHTS = (0.25, 0.25, 0.25, 0.25)
ARMS = ("equal_14k", "merge_aware_56k")
BOOT_REPS = 200
BOOT_SEED = 20261028


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_evaluator():
    spec = importlib.util.spec_from_file_location("deme_matched_eval", FORMAL_EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import official project evaluator: {FORMAL_EVALUATOR}")
    import sys
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def checkpoint(arm: str, branch: int) -> Path:
    if arm == "equal_14k":
        step = 14_000
        root = RUN_ROOT / "arms" / "equal"
    else:
        step = (14_500, 17_500, 12_000, 12_000)[branch]
        root = RUN_ROOT / "arms" / "merge_aware"
    return root / f"branch_{branch:02d}" / "output" / f"checkpoint-{step}" / "unet_ema_lora" / "diffusion_pytorch_model.bin"


def prepare_merge_aware_subset(dest: Path, source: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(N):
        src = source / f"sample_{i:05d}.png"
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = dest / src.name
        if not dst.exists():
            dst.symlink_to(src.resolve())
    for batch_i in range(math.ceil(N / BATCH)):
        src = source / f"batch_{batch_i:05d}.complete"
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = dest / src.name
        if not dst.exists():
            dst.write_text(src.read_text())


def fid_torch(mean, covariance, real_mean, real_cov, real_sqrt, torch):
    product = real_sqrt @ covariance @ real_sqrt
    product = (product + product.T) * 0.5
    root_trace = torch.sqrt(torch.linalg.eigvalsh(product).clamp_min(0)).sum()
    delta = mean - real_mean
    return delta @ delta + torch.trace(real_cov) + torch.trace(covariance) - 2 * root_trace


def paired_bootstrap(features: dict[str, np.ndarray], reference_path: Path, point_fids: dict[str, float]) -> dict:
    import torch

    device = torch.device("cuda:0")
    with np.load(reference_path) as ref:
        real_mean = torch.as_tensor(ref["mu"], dtype=torch.float64, device=device)
        real_cov = torch.as_tensor(ref["sigma"], dtype=torch.float64, device=device)
    eig, vec = torch.linalg.eigh(real_cov)
    real_sqrt = (vec * eig.clamp_min(0).sqrt().unsqueeze(0)) @ vec.T

    rng = np.random.default_rng(BOOT_SEED)
    paired_weights = []
    for _ in range(BOOT_REPS):
        selected = rng.integers(0, N, size=N, dtype=np.int32)
        paired_weights.append(np.bincount(selected, minlength=N).astype(np.float64))
    draws = np.empty((BOOT_REPS, 2), dtype=np.float64)
    for arm_i, arm in enumerate(ARMS):
        x = torch.as_tensor(features[arm], dtype=torch.float64, device=device)
        global_mean = x.mean(0)
        centered = x - global_mean
        n = x.shape[0]
        denominator = float(n - 1)
        full_cov = centered.T @ centered / denominator
        point = float(fid_torch(global_mean, full_cov, real_mean, real_cov, real_sqrt, torch).item())
        if abs(point - point_fids[arm]) > 2e-3:
            raise RuntimeError(f"Torch bootstrap FID disagrees for {arm}: {point} vs {point_fids[arm]}")
        for b in range(BOOT_REPS):
            w = torch.as_tensor(paired_weights[b], dtype=torch.float64, device=device)
            weighted_sum = centered.T @ w
            mean = global_mean + weighted_sum / n
            scatter = centered.T @ (centered * w[:, None]) - torch.outer(weighted_sum, weighted_sum) / n
            cov = scatter / denominator
            draws[b, arm_i] = float(fid_torch(mean, cov, real_mean, real_cov, real_sqrt, torch).item())
        del x, centered, full_cov
        torch.cuda.empty_cache()

    diff = draws[:, 1] - draws[:, 0]
    return {
        "method": "paired nonparametric image-index bootstrap; identical index resamples across the two models",
        "replicates": BOOT_REPS,
        "seed": BOOT_SEED,
        "point_difference_merge_aware_minus_equal": point_fids["merge_aware_56k"] - point_fids["equal_14k"],
        "bootstrap_mean": float(diff.mean()),
        "bootstrap_se": float(diff.std(ddof=1)),
        "percentile_95_ci": [float(v) for v in np.percentile(diff, [2.5, 97.5])],
        "probability_difference_below_zero": float(np.mean(diff < 0)),
        "scope": "finite-sample uncertainty conditional on these two fixed models and the fixed reference; not training-seed uncertainty",
    }


def main() -> None:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    module = load_evaluator()
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly the already authorized GPU0")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("Unexpected GPU visible to this process")

    ckpts = {arm: [checkpoint(arm, b) for b in range(4)] for arm in ARMS}
    for arm, paths in ckpts.items():
        if not all(p.is_file() and p.stat().st_size for p in paths):
            raise FileNotFoundError(f"Incomplete checkpoints for {arm}")
    updates = {"equal_14k": [14_000] * 4, "merge_aware_56k": [14_500, 17_500, 12_000, 12_000]}
    if any(sum(v) != 56_000 for v in updates.values()):
        raise AssertionError("The two compared arms must have exactly equal total optimizer updates")

    reference_path = Path(json.loads((RUN_ROOT / "arms/merge_aware/evaluation/fid_50k.json").read_text())["reference_stats"])
    sample_source = RUN_ROOT / "arms/merge_aware/evaluation" / f"samples_50k_seed{SEED}"
    plan = {
        "status": "locked_before_new_fid",
        "question": "At equal total branch updates (56K), does the Merge-aware allocation outperform equal 14K per branch?",
        "interpretation": "Exploratory checkpoint-matched diagnostic; 10K FID is not compared numerically with earlier FID-50K values.",
        "training_seed": 20261031,
        "branch_updates": updates,
        "total_optimizer_updates_each": 56_000,
        "merge_weights": list(WEIGHTS),
        "merge_formula": "theta_0 + sum_i 0.25 * (theta_i - theta_0)",
        "samples_per_arm": N,
        "ddim_steps": module.DDIM_STEPS,
        "sample_seed": SEED,
        "batch_size": module.SAMPLE_BATCH,
        "paired_rng_rule": "torch generator seed = sample_seed + batch_index; DDIM eta=0",
        "reference_stats": str(reference_path.resolve()),
        "checkpoint_paths": {arm: [str(p.resolve()) for p in paths] for arm, paths in ckpts.items()},
        "checkpoint_sha256": {arm: [sha256(p) for p in paths] for arm, paths in ckpts.items()},
        "merge_aware_samples_reused_from": str(sample_source.resolve()),
        "bootstrap_replicates": BOOT_REPS,
        "original_50k_result_known_before_this_posthoc_diagnostic": True,
        "limitations": [
            "This comparison controls total optimizer updates, not the signal-calibration cost.",
            "10K FID is a screening estimate and cannot be compared numerically with FID-50K.",
            "One training trajectory only; bootstrap does not estimate training-seed variation.",
        ],
    }
    plan_path = OUT / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise RuntimeError("Existing plan differs; refusing to overwrite")
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")

    equal_merge = OUT / "equal_14k" / "merge"
    equal_merged_path = module.merge_candidate(WEIGHTS, ckpts["equal_14k"], equal_merge)
    equal_merge_error = module.validate_final_merge(WEIGHTS, ckpts["equal_14k"], equal_merged_path)
    ma_record = json.loads((RUN_ROOT / "arms/merge_aware/evaluation/fid_50k.json").read_text())
    ma_merged_path = Path(ma_record["merged_weights"])
    ma_merge_error = module.validate_final_merge(WEIGHTS, ckpts["merge_aware_56k"], ma_merged_path)

    equal_samples = OUT / "equal_14k" / f"samples_10k_seed{SEED}"
    ma_samples = OUT / "merge_aware_56k" / f"samples_10k_seed{SEED}"
    prepare_merge_aware_subset(ma_samples, sample_source)
    if len(list(ma_samples.glob("sample_*.png"))) != N:
        raise RuntimeError("Incorrect Merge-aware subset size")

    start = time.time()
    module.wait_for_memory(4000)
    module.generate_samples(equal_merged_path, equal_samples, N, SEED, device)
    for batch_i in range(math.ceil(N / BATCH)):
        expected = (ma_samples / f"batch_{batch_i:05d}.complete").read_text()
        observed = (equal_samples / f"batch_{batch_i:05d}.complete").read_text()
        if observed != expected:
            raise RuntimeError(f"Paired RNG marker mismatch at batch {batch_i}")
    module.wait_for_memory(4000)
    ref_mean, ref_cov, actual_ref = module.ensure_reference_stats(device)
    if Path(actual_ref).resolve() != reference_path.resolve():
        raise RuntimeError("Reference statistics changed from the locked plan")

    point_fids = {}
    sample_dirs = {"equal_14k": equal_samples, "merge_aware_56k": ma_samples}
    for arm, path in sample_dirs.items():
        point_fids[arm] = module.fid_for_samples(path, ref_mean, ref_cov, device)

    block = module.InceptionV3.BLOCK_INDEX_BY_DIM[module.FID_DIMS]
    inception = module.InceptionV3([block]).to(device).eval()
    feature_meta = {}
    features = {}
    for arm, path in sample_dirs.items():
        generated = module.fid_score.get_activations(
            sorted(path.glob("sample_*.png")), inception, batch_size=module.FID_BATCH,
            dims=module.FID_DIMS, device=device, num_workers=2,
        )
        features[arm] = np.asarray(generated, dtype=np.float32)
        feature_path = OUT / f"features_{arm}.npy"
        np.save(feature_path, features[arm], allow_pickle=False)
        feature_meta[arm] = {
            "path": str(feature_path.resolve()),
            "sha256": sha256(feature_path),
            "shape": list(features[arm].shape),
            "dtype": str(features[arm].dtype),
        }
    del inception
    torch.cuda.empty_cache()
    boot = paired_bootstrap(features, reference_path, point_fids)

    result = {
        "status": "completed",
        "training_seed": 20261031,
        "updates_per_branch": updates,
        "total_updates": 56_000,
        "samples_per_arm": N,
        "ddim_steps": module.DDIM_STEPS,
        "sample_seed": SEED,
        "reference_stats": str(reference_path.resolve()),
        "fid_10k": point_fids,
        "merge_aware_minus_equal_fid_10k": point_fids["merge_aware_56k"] - point_fids["equal_14k"],
        "paired_bootstrap": boot,
        "merge_formula_max_abs_error": {"equal_14k": equal_merge_error, "merge_aware_56k": ma_merge_error},
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "feature_cache": feature_meta,
        "gpu_uuid": module.GPU_UUID,
        "gpu_name": torch.cuda.get_device_name(0),
        "elapsed_wall_seconds": time.time() - start,
        "interpretation_limit": "Exploratory 10K-sample paired comparison; same training seed and same total updates, but signal-calibration cost is not included in these 56K update totals.",
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
