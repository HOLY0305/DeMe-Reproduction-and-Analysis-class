#!/usr/bin/env python3
"""Screen reciprocal 2K branch transfers with fixed DeMe merge and FID protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022"
EVAL_ROOT = RUN_ROOT / "evaluation"
FIXED_SOURCE = ROOT / "deliverables/P06_20261020_01/source/patched"
sys.path.insert(0, str(FIXED_SOURCE))
sys.path.insert(0, str(RUN_ROOT))

import evaluate_and_merge as evaluation  # noqa: E402

SCREEN_SEED = 20261025
CONFIRM_SEED = 20261026
WEIGHTS = (0.25, 0.25, 0.25, 0.25)
SCHEDULES = {
    "equal_10k": (10000, 10000, 10000, 10000),
    "branch0_plus2k_branch2_minus2k": (12000, 10000, 8000, 10000),
    "branch2_plus2k_branch0_minus2k": (8000, 10000, 12000, 10000),
}
ACTIVE_TIME_DELTA_SECONDS_VS_EQUAL = {
    "equal_10k": 0.0,
    "branch0_plus2k_branch2_minus2k": 13.0,
    "branch2_plus2k_branch0_minus2k": -103.0,
}


def checkpoints_for(schedule: tuple[int, ...]) -> list[Path]:
    paths = []
    for branch, step in enumerate(schedule):
        path = (
            RUN_ROOT
            / f"branch_{branch:02d}"
            / "output"
            / f"checkpoint-{step}"
            / "unet_ema_lora"
            / "diffusion_pytorch_model.bin"
        )
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        paths.append(path)
    return paths


def main() -> None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected only the authorized CUDA device to be visible")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected visible GPU: {torch.cuda.get_device_name(0)}")
    device = torch.device("cuda:0")
    reference_mean, reference_cov, reference_path = evaluation.ensure_reference_stats(device)
    output_path = EVAL_ROOT / "horizon_sensitivity_20261023.json"
    output = {
        "status": "running",
        "question": "Does a reciprocal 2K horizon transfer between the probe-extreme branches change merged quality?",
        "branch_schedules_updates": {name: list(value) for name, value in SCHEDULES.items()},
        "merge_weights": list(WEIGHTS),
        "screen_samples": evaluation.SEARCH_SAMPLES,
        "screen_seed": SCREEN_SEED,
        "confirm_samples": evaluation.FINAL_SAMPLES,
        "confirm_seed": CONFIRM_SEED,
        "active_training_time_delta_seconds_vs_equal": ACTIVE_TIME_DELTA_SECONDS_VS_EQUAL,
        "reference_stats": str(reference_path.resolve()),
        "screen_results": {},
    }
    output_path.write_text(json.dumps(output, indent=2) + "\n")

    evaluation.SEARCH_SEED = SCREEN_SEED
    screen_results = {}
    for name, schedule in SCHEDULES.items():
        checkpoints = checkpoints_for(schedule)
        result = evaluation.evaluate_candidate(
            f"horizon_{name}",
            WEIGHTS,
            "posthoc_horizon_sensitivity_5k",
            checkpoints,
            reference_mean,
            reference_cov,
            device,
        )
        screen_results[name] = result
        output["screen_results"] = screen_results
        output_path.write_text(json.dumps(output, indent=2) + "\n")

    equal_fid = screen_results["equal_10k"]["fid_5k"]
    best_skew_name = min(
        (name for name in SCHEDULES if name != "equal_10k"),
        key=lambda name: screen_results[name]["fid_5k"],
    )
    best_skew_fid = screen_results[best_skew_name]["fid_5k"]
    output["best_skew_name"] = best_skew_name
    output["best_skew_fid_5k"] = best_skew_fid
    output["equal_fid_5k"] = equal_fid
    output["best_skew_delta_fid_5k_vs_equal"] = best_skew_fid - equal_fid

    if best_skew_fid >= equal_fid:
        output["confirmation"] = "not_run_no_skew_5k_improvement"
        output["status"] = "completed"
        output_path.write_text(json.dumps(output, indent=2) + "\n")
        return

    confirmations = {}
    for name in ("equal_10k", best_skew_name):
        checkpoints = checkpoints_for(SCHEDULES[name])
        merged_path = evaluation.merge_candidate(
            WEIGHTS, checkpoints, EVAL_ROOT / "horizon_sensitivity_20261023" / name / "merge_50k"
        )
        formula_error = evaluation.validate_final_merge(WEIGHTS, checkpoints, merged_path)
        sample_dir = EVAL_ROOT / "horizon_sensitivity_20261023" / name / f"samples_50k_seed{CONFIRM_SEED}"
        evaluation.generate_samples(
            merged_path, sample_dir, evaluation.FINAL_SAMPLES, CONFIRM_SEED, device
        )
        fid = evaluation.fid_for_samples(sample_dir, reference_mean, reference_cov, device)
        confirmations[name] = {
            "fid_50k": fid,
            "samples": evaluation.FINAL_SAMPLES,
            "ddim_steps": evaluation.DDIM_STEPS,
            "seed": CONFIRM_SEED,
            "merge_weights": list(WEIGHTS),
            "merged_weights": str(merged_path.resolve()),
            "merged_sha256": evaluation.sha256(merged_path),
            "merge_formula_max_abs_error": formula_error,
            "samples_dir": str(sample_dir.resolve()),
        }
        output["confirmations"] = confirmations
        output_path.write_text(json.dumps(output, indent=2) + "\n")
    output["confirm_fid_50k_delta_skew_vs_equal"] = (
        confirmations[best_skew_name]["fid_50k"] - confirmations["equal_10k"]["fid_50k"]
    )
    output["status"] = "completed"
    output_path.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
