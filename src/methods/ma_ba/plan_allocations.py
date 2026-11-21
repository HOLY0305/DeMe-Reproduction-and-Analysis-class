#!/usr/bin/env python3
"""Pre-register a compute-matched four-arm continuation from measured seed probes."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def sm_active_seconds(path: Path) -> float:
    total = 0.0
    rows = 0
    for line in path.read_text(errors="replace").splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3:
            continue
        try:
            sm = float(fields[2])
        except ValueError:
            continue
        total += max(0.0, sm) / 100.0
        rows += 1
    if rows == 0:
        raise RuntimeError(f"No per-process SM samples in {path}")
    return total


def local_signal(run_root: Path) -> dict:
    probe_dirs = [
        run_root / "evaluation" / "local_loss_20261301",
        run_root / "evaluation" / "local_loss_20261302",
    ]
    results = [json.loads((path / "result.json").read_text()) for path in probe_dirs]
    arrays = [np.load(path / "per_example_losses.npz") for path in probe_dirs]
    utilities_by_probe = []
    for result, archive in zip(results, arrays):
        intervals = result["checkpoint_sm_active_seconds"]
        per_branch = {}
        for branch in range(4):
            prefix = f"branch_{branch:02d}_step_"
            loss8 = archive[prefix + "8000_objective"]
            loss10 = archive[prefix + "10000_objective"]
            loss12 = archive[prefix + "12000_objective"]
            t1 = intervals[str(branch)]["8000_to_10000"]
            t2 = intervals[str(branch)]["10000_to_12000"]
            per_branch[branch] = 0.5 * ((loss8 - loss10) / t1 + (loss10 - loss12) / t2)
        utilities_by_probe.append(per_branch)
    averaged = {branch: 0.5 * (utilities_by_probe[0][branch] + utilities_by_probe[1][branch]) for branch in range(4)}
    means = {branch: float(values.mean()) for branch, values in averaged.items()}
    order = sorted(range(4), key=lambda branch: means[branch], reverse=True)
    paired = averaged[order[0]] - averaged[order[-1]]
    delta = float(paired.mean())
    se = float(paired.std(ddof=1) / math.sqrt(len(paired)))
    ci = [delta - 1.96 * se, delta + 1.96 * se]
    probe_orders = [
        sorted(range(4), key=lambda branch: float(probe[branch].mean()), reverse=True)
        for probe in utilities_by_probe
    ]
    positives = {branch: max(0.0, means[branch]) for branch in range(4)}
    stable_extremes = probe_orders[0][0] == probe_orders[1][0] and probe_orders[0][-1] == probe_orders[1][-1]
    clear = stable_extremes and sum(positives.values()) > 0.0
    shares = [positives[branch] / sum(positives.values()) for branch in range(4)] if clear else [0.25] * 4
    for archive in arrays:
        archive.close()
    return {
        "probe_dirs": [str(path.resolve()) for path in probe_dirs],
        "utility_mean_per_sm_active_second_by_branch": {str(k): v for k, v in means.items()},
        "ranking_best_to_worst": order,
        "independent_probe_rankings_best_to_worst": probe_orders,
        "top_minus_bottom_paired_95pct_normal_interval": ci,
        "highest_and_lowest_branches_agree_across_probes": stable_extremes,
        "decision_clear": clear,
        "allocation_shares": shares,
        "fallback": "equal" if not clear else None,
    }


def merge_signal(run_root: Path) -> dict:
    result_path = run_root / "evaluation" / "merge_utility_20261031" / "result.json"
    result = json.loads(result_path.read_text())
    utility = result["utility_calibration"]
    ranks = [utility["calibration_ranking_best_to_worst_branch"], utility["validation_ranking_best_to_worst_branch"]]
    by_bank = []
    for bank_name in ("calibration_bank", "validation_bank"):
        branch_data = utility[bank_name]
        by_bank.append({
            branch: float(branch_data[str(branch)]["quality_gain_per_interval_sm_active_second"])
            for branch in range(4)
        })
    mean_values = {branch: 0.5 * (by_bank[0][branch] + by_bank[1][branch]) for branch in range(4)}
    positives = {branch: max(0.0, mean_values[branch]) for branch in range(4)}
    stable_top = ranks[0][0] == ranks[1][0]
    positive_total = sum(positives.values())
    clear = stable_top and positive_total > 0.0
    shares = [positives[branch] / positive_total for branch in range(4)] if clear else [0.25] * 4
    return {
        "result_path": str(result_path.resolve()),
        "utility_mean_per_sm_active_second_by_branch": {str(k): v for k, v in mean_values.items()},
        "bank_rankings_best_to_worst": ranks,
        "highest_utility_branch_agrees_across_banks": stable_top,
        "decision_clear": clear,
        "allocation_shares": shares,
        "fallback": "equal" if not clear else None,
    }


def profile_time(profile_root: Path, name: str) -> float:
    return sm_active_seconds(profile_root / f"{name}.pmon.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    profile_root = run_root / "evaluation_profiles"
    output = args.output or (run_root / "evaluation" / "allocation.json")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite allocation decision: {output}")

    branch_costs = {}
    for branch in range(4):
        branch_root = run_root / f"branch_{branch:02d}"
        local_result = json.loads((run_root / "evaluation" / "local_loss_20261301" / "result.json").read_text())
        intervals = local_result["checkpoint_sm_active_seconds"][str(branch)]
        wall_intervals = local_result["checkpoint_wall_seconds"][str(branch)]
        active_4k = float(intervals["8000_to_10000"] + intervals["10000_to_12000"])
        wall_4k = float(wall_intervals["8000_to_10000"] + wall_intervals["10000_to_12000"])
        branch_costs[str(branch)] = {
            "8k_to_12k_sm_active_seconds_for_4k_updates": active_4k,
            "sm_active_seconds_per_update": active_4k / 4000.0,
            "8k_to_12k_wall_seconds_for_4k_updates": wall_4k,
            "wall_seconds_per_update": wall_4k / 4000.0,
        }

    t_local = profile_time(profile_root, "local_probe_a") + profile_time(profile_root, "local_probe_b")
    t_merge = profile_time(profile_root, "merge_proxy")
    t_8k_total = 0.5 * sum(item["8k_to_12k_sm_active_seconds_for_4k_updates"] for item in branch_costs.values())
    budget = max(t_local + t_8k_total, t_merge + t_8k_total)
    local = local_signal(run_root)
    merge = merge_signal(run_root)
    equal_shares = [0.25] * 4
    fixed_shares = [0.20, 0.25, 0.30, 0.25]
    arm_specs = {
        "equal": (0.0, equal_shares),
        "fixed_skew": (0.0, fixed_shares),
        "local_loss": (t_local, local["allocation_shares"]),
        "merge_aware": (t_merge, merge["allocation_shares"]),
    }
    arms = {}
    for name, (signal_cost, shares) in arm_specs.items():
        training_budget = budget - signal_cost
        updates = []
        predicted_seconds = []
        for branch, share in enumerate(shares):
            per_update = branch_costs[str(branch)]["sm_active_seconds_per_update"]
            raw_updates = training_budget * share / per_update
            n_updates = int(raw_updates // 100) * 100
            updates.append(n_updates)
            predicted_seconds.append(n_updates * per_update)
        training_seconds = sum(predicted_seconds)
        arms[name] = {
            "signal_evaluation_sm_active_seconds_charged": signal_cost,
            "training_sm_active_seconds_budget": training_budget,
            "allocation_shares": shares,
            "continuation_updates_per_branch": updates,
            "continuation_updates_total": sum(updates),
            "predicted_training_sm_active_seconds": training_seconds,
            "predicted_post_prefix_total_sm_active_seconds": signal_cost + training_seconds,
            "residual_vs_common_budget_sm_active_seconds": budget - signal_cost - training_seconds,
            "final_branch_updates": [12000 + value for value in updates],
        }
    payload = {
        "status": "locked_before_final_fid",
        "created_epoch": time.time(),
        "training_seed": args.seed,
        "run_root": str(run_root),
        "gpu_active_time_measure": "sum per-process SM percent / 100 for 1-second nvidia-smi pmon samples",
        "budget_definition": "B=max(T_merge_proxy+T_8K_total,T_local_probe+T_8K_total); T_8K_total is +2K updates per branch, 8K total",
        "signal_costs": {
            "local_probe_sm_active_seconds": t_local,
            "merge_proxy_sm_active_seconds": t_merge,
            "T_8K_total_sm_active_seconds": t_8k_total,
            "common_post_prefix_budget_B_sm_active_seconds": budget,
        },
        "per_branch_training_rate": branch_costs,
        "local_loss_signal": local,
        "merge_aware_signal": merge,
        "arms": arms,
        "rounding": "branch continuation updates rounded down to nearest 100; residual GPU-active seconds retained explicitly",
        "final_50k_fid_not_read": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
