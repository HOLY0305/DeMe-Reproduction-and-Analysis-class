#!/usr/bin/env python3
"""Evaluate a 0.25 equal-weight neighborhood, then confirm its best point at 50K."""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022"
EVAL_ROOT = RUN_ROOT / "evaluation"
FIXED_SOURCE = ROOT / "deliverables/P06_20261020_01/source/patched"
sys.path.insert(0, str(FIXED_SOURCE))
sys.path.insert(0, str(RUN_ROOT))

# This module pins the authorized GPU before importing torch and reuses the
# exact sampling, merge, and FID implementations used for the completed run.
import evaluate_and_merge as evaluation  # noqa: E402


def candidates() -> list[tuple[str, tuple[float, ...]]]:
    result = []
    for donor, receiver in itertools.permutations(range(4), 2):
        weights = [0.25] * 4
        weights[donor] -= 0.25
        weights[receiver] += 0.25
        result.append((f"fine_transfer_b{donor}_to_b{receiver}", tuple(weights)))
    return result


def main() -> None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected only the previously authorized GPU to be visible")
    device = torch.device("cuda:0")
    checkpoints = evaluation.branch_checkpoints()
    ref_mean, ref_cov, ref_path = evaluation.ensure_reference_stats(device)
    base_result_path = EVAL_ROOT / "final_fid.json"
    base_result = json.loads(base_result_path.read_text())
    equal_weights = [0.25] * 4
    if base_result.get("weights") != equal_weights or base_result.get("status") != "completed":
        raise RuntimeError("Expected the completed equal-weight 50K anchor before local refinement")

    output_path = EVAL_ROOT / "merge_refinement_20261023.json"
    output = {
        "status": "running",
        "selection_rule": "lowest 5K FID among 12 one-way 0.25 transfers; compare against existing equal anchor",
        "candidate_seed": evaluation.SEARCH_SEED,
        "candidate_samples": evaluation.SEARCH_SAMPLES,
        "confirmation_seed": evaluation.FINAL_SEED,
        "confirmation_samples": evaluation.FINAL_SAMPLES,
        "baseline_equal_weights": equal_weights,
        "baseline_equal_fid_50k": base_result["fid_50k"],
        "reference_stats": str(ref_path.resolve()),
        "candidate_results": [],
    }
    output_path.write_text(json.dumps(output, indent=2) + "\n")

    results = []
    for candidate_id, weights in candidates():
        result = evaluation.evaluate_candidate(
            candidate_id,
            weights,
            "fine_equal_anchor_transfer_0.25",
            checkpoints,
            ref_mean,
            ref_cov,
            device,
        )
        results.append(result)
        output["candidate_results"] = results
        output_path.write_text(json.dumps(output, indent=2) + "\n")

    winner = min(results, key=lambda item: item["fid_5k"])
    output["selected_candidate_id"] = winner["candidate_id"]
    output["selected_weights"] = winner["weights"]
    output["selected_fid_5k"] = winner["fid_5k"]
    output["equal_anchor_fid_5k"] = min(
        item["fid_5k"]
        for item in json.loads((EVAL_ROOT / "summary.json").read_text())["candidate_results"]
        if item["weights"] == equal_weights
    )
    output["fid_5k_delta_vs_equal"] = output["selected_fid_5k"] - output["equal_anchor_fid_5k"]

    if winner["weights"] == equal_weights or output["fid_5k_delta_vs_equal"] >= 0:
        output["confirmation"] = "not_run_no_5k_improvement_over_equal_anchor"
        output["status"] = "completed"
        output_path.write_text(json.dumps(output, indent=2) + "\n")
        return

    merged_path = evaluation.merge_candidate(
        tuple(winner["weights"]), checkpoints, EVAL_ROOT / "merge_refinement_20261023" / "merge"
    )
    formula_error = evaluation.validate_final_merge(tuple(winner["weights"]), checkpoints, merged_path)
    sample_dir = EVAL_ROOT / "merge_refinement_20261023" / "samples_50k_seed20261024"
    evaluation.generate_samples(
        merged_path, sample_dir, evaluation.FINAL_SAMPLES, evaluation.FINAL_SEED, device
    )
    fid = evaluation.fid_for_samples(sample_dir, ref_mean, ref_cov, device)
    output["confirmation"] = {
        "status": "completed",
        "fid_50k": fid,
        "same_seed_equal_anchor_fid_50k": base_result["fid_50k"],
        "delta_vs_equal_anchor": fid - base_result["fid_50k"],
        "samples": evaluation.FINAL_SAMPLES,
        "ddim_steps": evaluation.DDIM_STEPS,
        "seed": evaluation.FINAL_SEED,
        "weights": winner["weights"],
        "merged_weights": str(merged_path.resolve()),
        "merged_sha256": evaluation.sha256(merged_path),
        "merge_formula_max_abs_error": formula_error,
        "samples_dir": str(sample_dir.resolve()),
    }
    output["status"] = "completed"
    output_path.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
