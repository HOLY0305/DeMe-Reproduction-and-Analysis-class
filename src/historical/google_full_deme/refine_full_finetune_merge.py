#!/usr/bin/env python3
"""Complete the missing quarter-step local merge search for the full DeMe run."""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028"
os.environ["DEME_RUN_ROOT"] = str(RUN_ROOT)
FIXED_SOURCE = ROOT / "deliverables/P06_20261020_01/source/patched"
sys.path.insert(0, str(FIXED_SOURCE))

EVALUATOR_PATH = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py"
spec = importlib.util.spec_from_file_location("deme_eval", EVALUATOR_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load fixed evaluator: {EVALUATOR_PATH}")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def corrected_local_candidates(best_weights: tuple[float, ...]) -> list[tuple[str, tuple[float, ...]]]:
    # Include the center point along with +/-0.25 neighbors. The original helper
    # omitted the center, which made every neighbor of the equal-weight anchor
    # coincide with an already-scored coarse-grid point.
    per_coordinate = []
    for weight in best_weights:
        per_coordinate.append(
            sorted(
                {
                    round(max(0.0, weight - 0.25), 8),
                    round(weight, 8),
                    round(min(1.0, weight + 0.25), 8),
                }
            )
        )
    grid = {
        ev.candidate_key(values)
        for values in itertools.product(*per_coordinate)
        if sum(values) <= 1.0 + 1e-8
    }
    coarse = {ev.candidate_key(weights) for _, weights in ev.coarse_candidates()}
    new_points = sorted(grid - coarse)
    return [(f"finefix_{i:02d}", weights) for i, weights in enumerate(new_points)]


def main() -> None:
    if not ev.torch.cuda.is_available() or ev.torch.cuda.device_count() != 1:
        raise RuntimeError("Refinement requires only the authorized CUDA device to be visible")
    if ev.torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("Visible CUDA device is not the authorized Tesla V100")

    evaluation_root = ev.EVAL_ROOT
    old_summary_path = evaluation_root / "summary.json"
    old_summary = json.loads(old_summary_path.read_text())
    if old_summary.get("status") != "completed":
        raise RuntimeError("Existing coarse search is not complete")
    best_coarse = min(old_summary["candidate_results"], key=lambda row: row["fid_5k"])
    center = tuple(float(value) for value in best_coarse["weights"])
    candidates = corrected_local_candidates(center)
    ev.log(f"Local refinement center={center}; unique missing candidates={len(candidates)}")

    device = ev.torch.device("cuda:0")
    checkpoints = ev.branch_checkpoints()
    ev.wait_for_memory(4000)
    reference_mean, reference_cov, reference_stats = ev.ensure_reference_stats(device)
    fine_results = []
    refinement_path = evaluation_root / "fine_refinement_summary.json"

    for candidate_id, weights in candidates:
        ev.wait_for_memory(4000)
        result = ev.evaluate_candidate(
            candidate_id, weights, "fine_local_quarter_step", checkpoints,
            reference_mean, reference_cov, device,
        )
        fine_results.append(result)
        refinement_path.write_text(
            json.dumps(
                {
                    "status": "running",
                    "center_weights": list(center),
                    "coarse_candidates_reused": old_summary["coarse_candidates"],
                    "fine_candidates_planned": len(candidates),
                    "fine_candidates_completed": len(fine_results),
                    "candidate_results": fine_results,
                },
                indent=2,
            )
            + "\n"
        )

    all_candidates = old_summary["candidate_results"] + [
        {
            "candidate_id": row["candidate_id"],
            "weights": row["weights"],
            "fid_5k": row["fid_5k"],
        }
        for row in fine_results
    ]
    selected = min(all_candidates, key=lambda row: row["fid_5k"])
    original_fid = json.loads((evaluation_root / "final_fid.json").read_text())
    selected_weights = [float(value) for value in selected["weights"]]

    if selected_weights == [float(value) for value in original_fid["weights"]]:
        final_fid = original_fid
        final_fid_path = evaluation_root / "final_fid.json"
        final_model = Path(original_fid["merged_weights"])
        ev.log("Local refinement did not beat the existing 50K-selected merge; reusing original final model and FID")
    else:
        final_model = ev.merge_candidate(
            tuple(selected_weights), checkpoints, evaluation_root / "final_merge_refined"
        )
        formula_error = ev.validate_final_merge(tuple(selected_weights), checkpoints, final_model)
        sample_dir = evaluation_root / "final_samples_50k_refined"
        ev.wait_for_memory(4000)
        ev.generate_samples(final_model, sample_dir, ev.FINAL_SAMPLES, ev.FINAL_SEED, device)
        fid = ev.fid_for_samples(sample_dir, reference_mean, reference_cov, device)
        final_fid = {
            "status": "completed",
            "fid_50k": fid,
            "samples": ev.FINAL_SAMPLES,
            "ddim_steps": ev.DDIM_STEPS,
            "seed": ev.FINAL_SEED,
            "weights": selected_weights,
            "selected_candidate_id": selected["candidate_id"],
            "selected_candidate_fid_5k": selected["fid_5k"],
            "reference_stats": str(reference_stats.resolve()),
            "merged_weights": str(final_model.resolve()),
            "merged_sha256": ev.sha256(final_model),
            "merge_formula_max_abs_error": formula_error,
            "samples_dir": str(sample_dir.resolve()),
        }
        final_fid_path = evaluation_root / "final_fid_refined.json"
        final_fid_path.write_text(json.dumps(final_fid, indent=2) + "\n")

    refinement_path.write_text(
        json.dumps(
            {
                "status": "completed",
                "coarse_candidates_reused": old_summary["coarse_candidates"],
                "fine_candidates_completed": len(fine_results),
                "center_weights": list(center),
                "selected_candidate_id": selected["candidate_id"],
                "selected_weights": selected_weights,
                "selected_fid_5k": selected["fid_5k"],
                "final_fid_50k": final_fid["fid_50k"],
                "final_fid_path": str(final_fid_path.resolve()),
                "final_model_path": str(final_model.resolve()),
                "candidate_results": fine_results,
            },
            indent=2,
        )
        + "\n"
    )
    ev.log(
        f"Refinement complete; selected={selected['candidate_id']} weights={selected_weights} "
        f"FID-5K={selected['fid_5k']:.6f} final FID-50K={final_fid['fid_50k']:.6f}"
    )


if __name__ == "__main__":
    main()
