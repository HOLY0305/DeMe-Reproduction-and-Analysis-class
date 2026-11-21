#!/usr/bin/env python3
"""Calibrate merge-aware branch utility on existing checkpoints; no training."""

from __future__ import annotations

import json
import math
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
RUN_ROOT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022"
EVAL_ROOT = RUN_ROOT / "evaluation"
FIXED_SOURCE = ROOT / "deliverables/P06_20261020_01/source/patched"
sys.path.insert(0, str(FIXED_SOURCE))
sys.path.insert(0, str(RUN_ROOT))

# Import first: the existing evaluator pins CUDA_VISIBLE_DEVICES to the approved UUID.
import evaluate_and_merge as evaluation  # noqa: E402

sys.path.insert(0, str(ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/scripts"))
from heldout_checkpoint_loss import checkpoint_interval_seconds, checkpoint_interval_sm_active_seconds  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


OUTPUT_ROOT = EVAL_ROOT / "merge_utility_calibration_20261024"
SAMPLES_PER_BANK = 4096
CALIBRATION_SEED = 20261029
VALIDATION_SEED = 20261030
UTILITY_COST_MEASURE = "wall"
WEIGHTS = (0.25, 0.25, 0.25, 0.25)
UPDATE_INTERVAL_WALL_SECONDS = {
    0: 1184,  # branch_00 log: checkpoint 8K 20:07:36 -> 12K 20:27:20
    1: 1168,  # branch_01 log: checkpoint 8K 21:43:50 -> 12K 22:03:18
    2: 1153,  # branch_02 logs: 8K->10K 578s; resumed 10K->12K 575s
    3: 1132,  # branch_03 log: checkpoint 8K 01:04:44 -> 12K 01:23:36
}


def checkpoint(branch: int, step: int) -> Path:
    return (
        RUN_ROOT
        / f"branch_{branch:02d}"
        / "output"
        / f"checkpoint-{step}"
        / "unet_ema_lora"
        / "diffusion_pytorch_model.bin"
    )


def candidate_specs() -> list[dict]:
    specs = [{"candidate_id": "equal_10k", "changed_branch": None, "checkpoint_steps": [10000] * 4}]
    for branch in range(4):
        for direction, step in (("minus2k", 8000), ("plus2k", 12000)):
            steps = [10000] * 4
            steps[branch] = step
            specs.append(
                {
                    "candidate_id": f"branch{branch}_{direction}",
                    "changed_branch": branch,
                    "direction": direction,
                    "checkpoint_steps": steps,
                }
            )
    return specs


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_plan(specs: list[dict]) -> dict:
    is_new_training_seed = RUN_ROOT != Path(__file__).resolve().parents[1]
    checkpoints = {
        f"branch_{branch:02d}_{step}": {
            "path": str(checkpoint(branch, step).resolve()),
            "sha256": evaluation.sha256(checkpoint(branch, step)),
        }
        for branch in range(4)
        for step in (8000, 10000, 12000)
    }
    cost_label = (
        "wall seconds between logged checkpoint saves for 8K->12K updates; branch 2 sums two uninterrupted intervals across resume; not attributable per-process GPU-active seconds on the shared device"
        if UTILITY_COST_MEASURE == "wall"
        else "per-process SM-active seconds integrated from 1-second nvidia-smi pmon samples between the logged 8K and 12K optimizer updates"
    )
    cost_key = "training_cost_interval_wall_seconds" if UTILITY_COST_MEASURE == "wall" else "training_cost_interval_sm_active_seconds"
    return {
        "question": (
            "For this independent training seed, do merge-aware finite-difference FID utilities rank branch updates consistently across latent banks?"
            if is_new_training_seed
            else "Do merge-aware finite-difference FID utilities for branch training horizon rank consistently across independent latent banks?"
        ),
        "training_performed": is_new_training_seed,
        "new_samples_generated": True,
        "method": "preserved DeMe TaskVector.learn_addition",
        "merge_formula": "theta_0 + sum_i 0.25 * (theta_i - theta_0)",
        "gpu_uuid": evaluation.GPU_UUID,
        "gpu_name": "Tesla V100-SXM2-32GB",
        "ddim_steps": evaluation.DDIM_STEPS,
        "samples_per_candidate_per_bank": SAMPLES_PER_BANK,
        "batch_size": evaluation.SAMPLE_BATCH,
        "calibration_seed": CALIBRATION_SEED,
        "validation_seed": VALIDATION_SEED,
        "seed_rule": "seed + batch_index, shared by every candidate within a bank; eta=0",
        "fid_reference": str((EVAL_ROOT / "reference/cifar10_train_pytorch_fid_v030.npz").resolve()),
        "fid_implementation": "pytorch-fid==0.3.0 InceptionV3 pool3 2048D",
        "training_cost_denominator": cost_label,
        cost_key: {str(key): value for key, value in UPDATE_INTERVAL_WALL_SECONDS.items()},
        "branch_checkpoints": checkpoints,
        "candidates": specs,
        "interpretation": (
            "Exploratory utility measurement for one independent training seed; proxy banks do not establish final FID quality or multi-seed allocator benefit."
            if is_new_training_seed
            else "Exploratory proxy calibration only; neither bank estimates training-seed uncertainty or establishes online allocator benefit."
        ),
    }


def rank_correlation(left: list[float], right: list[float]) -> float:
    from scipy.stats import rankdata

    return float(np.corrcoef(rankdata(left), rankdata(right))[0, 1])


def main() -> None:
    global RUN_ROOT, OUTPUT_ROOT, SAMPLES_PER_BANK, CALIBRATION_SEED, VALIDATION_SEED
    global UPDATE_INTERVAL_WALL_SECONDS, UTILITY_COST_MEASURE
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--samples-per-bank", type=int, default=SAMPLES_PER_BANK)
    parser.add_argument("--bank-seeds", type=int, nargs=2, default=(CALIBRATION_SEED, VALIDATION_SEED))
    parser.add_argument("--cost-measure", choices=("wall", "sm-active"), default="wall")
    args = parser.parse_args()
    RUN_ROOT = args.run_root.resolve()
    OUTPUT_ROOT = args.output_root.resolve()
    SAMPLES_PER_BANK = args.samples_per_bank
    CALIBRATION_SEED, VALIDATION_SEED = args.bank_seeds
    UTILITY_COST_MEASURE = args.cost_measure

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly the already approved CUDA device to be visible")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected device: {torch.cuda.get_device_name(0)}")

    if UTILITY_COST_MEASURE == "sm-active":
        UPDATE_INTERVAL_WALL_SECONDS = {
            branch: sum(checkpoint_interval_sm_active_seconds(RUN_ROOT / f"branch_{branch:02d}").values())
            for branch in range(4)
        }
    elif RUN_ROOT != Path(__file__).resolve().parents[1]:
        UPDATE_INTERVAL_WALL_SECONDS = {
            branch: sum(checkpoint_interval_seconds(RUN_ROOT / f"branch_{branch:02d}").values())
            for branch in range(4)
        }

    for branch in range(4):
        status = RUN_ROOT / f"branch_{branch:02d}" / "status.txt"
        if not status.is_file() or not status.read_text().startswith("COMPLETE "):
            raise RuntimeError(f"Branch {branch} is not complete: {status}")
        for step in (8000, 10000, 12000):
            if not checkpoint(branch, step).is_file():
                raise FileNotFoundError(checkpoint(branch, step))

    specs = candidate_specs()
    plan = build_plan(specs)
    plan_path = OUTPUT_ROOT / "plan.json"
    result_path = OUTPUT_ROOT / "result.json"
    if OUTPUT_ROOT.exists():
        if not plan_path.is_file() or json.loads(plan_path.read_text()) != plan:
            raise RuntimeError(f"Output exists with a different or missing plan: {OUTPUT_ROOT}")
    else:
        OUTPUT_ROOT.mkdir(parents=True)
        save_json(plan_path, plan)

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA visibility changed during setup")
    device = torch.device("cuda:0")
    reference_mean, reference_cov, reference_path = evaluation.ensure_reference_stats(device)
    if Path(reference_path).resolve() != Path(plan["fid_reference"]).resolve():
        raise RuntimeError("FID reference differs from the locked plan")

    result = json.loads(result_path.read_text()) if result_path.is_file() else {
        "status": "running",
        "plan": str(plan_path.resolve()),
        "candidate_results": {},
    }
    save_json(result_path, result)

    for spec in specs:
        candidate_id = spec["candidate_id"]
        if result["candidate_results"].get(candidate_id, {}).get("status") == "completed":
            continue
        started = time.time()
        checkpoints = [checkpoint(branch, step) for branch, step in enumerate(spec["checkpoint_steps"])]
        candidate_dir = OUTPUT_ROOT / candidate_id
        merged_dir = candidate_dir / "merge"
        merged_path = merged_dir / "diffusion_pytorch_model.bin"
        candidate_dir.mkdir(parents=True, exist_ok=True)

        evaluation.wait_for_memory(4000)
        merge_start = time.time()
        if not merged_path.is_file():
            merged_path = evaluation.merge_candidate(WEIGHTS, checkpoints, merged_dir)
        merge_seconds = time.time() - merge_start
        formula_error = evaluation.validate_final_merge(WEIGHTS, checkpoints, merged_path)

        bank_results = {}
        for bank, seed in (("calibration", CALIBRATION_SEED), ("validation", VALIDATION_SEED)):
            sample_dir = candidate_dir / f"samples_{bank}_{seed}"
            sample_start = time.time()
            evaluation.generate_samples(merged_path, sample_dir, SAMPLES_PER_BANK, seed, device)
            sample_seconds = time.time() - sample_start
            evaluation.wait_for_memory(4000)
            fid_start = time.time()
            fid = evaluation.fid_for_samples(sample_dir, reference_mean, reference_cov, device)
            fid_seconds = time.time() - fid_start
            bank_results[bank] = {
                "seed": seed,
                "samples": SAMPLES_PER_BANK,
                "fid": fid,
                "samples_dir": str(sample_dir.resolve()),
                "sample_wall_seconds": sample_seconds,
                "fid_wall_seconds": fid_seconds,
            }

        candidate_result = {
            "status": "completed",
            **spec,
            "weights": list(WEIGHTS),
            "merged_weights": str(merged_path.resolve()),
            "merged_sha256": evaluation.sha256(merged_path),
            "merge_formula_max_abs_error": formula_error,
            "merge_wall_seconds": merge_seconds,
            "banks": bank_results,
            "candidate_wall_seconds": time.time() - started,
        }
        result["candidate_results"][candidate_id] = candidate_result
        save_json(result_path, result)
        evaluation.log(
            f"{candidate_id}: calibration FID={bank_results['calibration']['fid']:.6f}; "
            f"validation FID={bank_results['validation']['fid']:.6f}"
        )

    by_id = result["candidate_results"]
    utility_by_bank = {}
    for bank in ("calibration", "validation"):
        branch_utilities = {}
        for branch in range(4):
            fid_minus = by_id[f"branch{branch}_minus2k"]["banks"][bank]["fid"]
            fid_plus = by_id[f"branch{branch}_plus2k"]["banks"][bank]["fid"]
            quality_gain = fid_minus - fid_plus
            cost_seconds = UPDATE_INTERVAL_WALL_SECONDS[branch]
            utility_key = (
                "quality_gain_per_interval_wall_second"
                if UTILITY_COST_MEASURE == "wall"
                else "quality_gain_per_interval_sm_active_second"
            )
            branch_utilities[str(branch)] = {
                "fid_at_8k": fid_minus,
                "fid_at_12k": fid_plus,
                "quality_gain_8k_to_12k": quality_gain,
                ("training_interval_wall_seconds_for_4k_updates" if UTILITY_COST_MEASURE == "wall" else "training_interval_sm_active_seconds_for_4k_updates"): cost_seconds,
                utility_key: quality_gain / cost_seconds,
                "positive_means_more_updates_lower_fid": True,
            }
        utility_by_bank[bank] = branch_utilities

    calibration_values = [utility_by_bank["calibration"][str(branch)][utility_key] for branch in range(4)]
    validation_values = [utility_by_bank["validation"][str(branch)][utility_key] for branch in range(4)]
    cost_name = "wall seconds" if UTILITY_COST_MEASURE == "wall" else "SM-active seconds"
    result["utility_calibration"] = {
        "definition": f"(FID_at_8K - FID_at_12K) / per-branch 8K-to-12K training {cost_name}; positive means adding branch training time reduced FID",
        "calibration_bank": utility_by_bank["calibration"],
        "validation_bank": utility_by_bank["validation"],
        "spearman_rank_correlation_calibration_vs_validation": rank_correlation(calibration_values, validation_values),
        "calibration_ranking_best_to_worst_branch": [int(x) for x in np.argsort(calibration_values)[::-1]],
        "validation_ranking_best_to_worst_branch": [int(x) for x in np.argsort(validation_values)[::-1]],
        "limitations": [
            "Only one existing training trajectory; no online training or training-seed replication.",
            "FID-4096 is an exploratory proxy; the two independent latent banks test sample-seed ranking stability, not final FID-50K quality.",
            "Training cost denominator is checkpoint-interval wall time, not per-process GPU-active seconds, because the GPU was shared.",
        ],
    }
    result["status"] = "completed"
    save_json(result_path, result)
    print(json.dumps(result["utility_calibration"], indent=2))


if __name__ == "__main__":
    main()
