#!/usr/bin/env python3
"""Lock a two-arm equal-vs-merge-aware continuation after fresh seed-32 probes."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path


ROOT = Path("/raid/huanghonglin/workspace/Generative")
BASE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022"
RUN_ROOT = BASE / "runs/ma_ba_online_allocation_20261024/common_seed_20261032"
SCRIPTS = BASE / "scripts"
sys.path.insert(0, str(SCRIPTS))
from heldout_checkpoint_loss import checkpoint_interval_sm_active_seconds  # noqa: E402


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
        raise RuntimeError("No attributable SM-active samples in " + str(path))
    return total


def main() -> None:
    output = RUN_ROOT / "evaluation" / "allocation.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite the locked allocation: " + str(output))
    signal_dir = RUN_ROOT / "evaluation" / "merge_utility_seed20261032"
    signal_result = json.loads((signal_dir / "result.json").read_text())
    if signal_result.get("status") != "completed":
        raise RuntimeError("Fresh merge-aware utility calibration is incomplete")
    utility = signal_result["utility_calibration"]

    rankings = [
        utility["calibration_ranking_best_to_worst_branch"],
        utility["validation_ranking_best_to_worst_branch"],
    ]
    values_by_bank = []
    for bank_name in ("calibration_bank", "validation_bank"):
        data = utility[bank_name]
        values_by_bank.append({
            branch: float(data[str(branch)]["quality_gain_per_interval_sm_active_second"])
            for branch in range(4)
        })
    mean_values = {
        branch: 0.5 * (values_by_bank[0][branch] + values_by_bank[1][branch])
        for branch in range(4)
    }
    positives = {branch: max(0.0, value) for branch, value in mean_values.items()}
    positive_total = sum(positives.values())
    stable_top = rankings[0][0] == rankings[1][0]
    clear = stable_top and positive_total > 0.0
    shares = (
        [positives[branch] / positive_total for branch in range(4)]
        if clear else [0.25] * 4
    )

    branch_costs = {}
    for branch in range(4):
        measured = checkpoint_interval_sm_active_seconds(RUN_ROOT / ("branch_%02d" % branch))
        active_4k = float(measured["8000_to_10000"] + measured["10000_to_12000"])
        branch_costs[str(branch)] = {
            "8k_to_12k_sm_active_seconds_for_4k_updates": active_4k,
            "sm_active_seconds_per_update": active_4k / 4000.0,
        }

    signal_cost = sm_active_seconds(RUN_ROOT / "evaluation_profiles" / "merge_signal.pmon.csv")
    t_8k_total = 0.5 * sum(
        item["8k_to_12k_sm_active_seconds_for_4k_updates"]
        for item in branch_costs.values()
    )
    budget = signal_cost + t_8k_total

    def arm_plan(name: str, arm_shares: list[float], charged_signal: float) -> dict:
        training_budget = budget - charged_signal
        updates = []
        predicted = []
        for branch, share in enumerate(arm_shares):
            per_update = branch_costs[str(branch)]["sm_active_seconds_per_update"]
            count = int((training_budget * share / per_update) // 100) * 100
            updates.append(count)
            predicted.append(count * per_update)
        total_train = sum(predicted)
        return {
            "signal_evaluation_sm_active_seconds_charged": charged_signal,
            "training_sm_active_seconds_budget": training_budget,
            "allocation_shares": arm_shares,
            "continuation_updates_per_branch": updates,
            "continuation_updates_total": sum(updates),
            "predicted_training_sm_active_seconds": total_train,
            "predicted_post_prefix_total_sm_active_seconds": charged_signal + total_train,
            "residual_vs_common_budget_sm_active_seconds": budget - charged_signal - total_train,
            "final_branch_updates": [12000 + count for count in updates],
        }

    payload = {
        "status": "locked_before_final_fid" if clear else "stopped_signal_unstable",
        "created_epoch": time.time(),
        "training_seed": 20261032,
        "run_root": str(RUN_ROOT.resolve()),
        "purpose": "Fresh merge-aware signal confirmation against Equal; fixed-skew and local-loss arms pruned based on seed-31 results.",
        "gpu_active_time_measure": "sum per-process SM percent / 100 for 1-second nvidia-smi pmon samples",
        "budget_definition": "B=T_merge_signal+T_8K_total; T_8K_total is +2K updates on each of four branches.",
        "signal_costs": {
            "merge_signal_sm_active_seconds": signal_cost,
            "T_8K_total_sm_active_seconds": t_8k_total,
            "common_post_prefix_budget_B_sm_active_seconds": budget,
        },
        "per_branch_training_rate": branch_costs,
        "merge_aware_signal": {
            "result_path": str((signal_dir / "result.json").resolve()),
            "utility_mean_per_sm_active_second_by_branch": {str(k): v for k, v in mean_values.items()},
            "bank_rankings_best_to_worst": rankings,
            "highest_utility_branch_agrees_across_banks": stable_top,
            "decision_clear": clear,
            "allocation_shares": shares,
            "fallback": None if clear else "equal; stop before continuation to avoid duplicating arms",
        },
        "arms": {},
        "final_50k_fid_not_read": True,
        "sample_seed": 20261402,
        "merge_weights": [0.25, 0.25, 0.25, 0.25],
        "rounding": "Continuation updates rounded down to the nearest 100.",
    }
    if clear:
        payload["arms"] = {
            "equal": arm_plan("equal", [0.25] * 4, 0.0),
            "merge_aware": arm_plan("merge_aware", shares, signal_cost),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
