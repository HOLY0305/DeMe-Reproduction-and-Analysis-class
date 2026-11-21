#!/usr/bin/env python3
"""Merge and evaluate one preregistered allocation arm at FID-50K."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


ROOT = Path("/raid/huanghonglin/workspace/Generative")
BASE = ROOT / "deliverables" / "DEME_REAL_EXPERIMENT_20261022"
EXPERIMENT = BASE / "runs" / "ma_ba_online_allocation_20261024"
EVALUATOR = BASE / "runs" / "formal_baseline_20261022" / "evaluate_and_merge.py"
ARM_NAMES = ("equal", "fixed_skew", "local_loss", "merge_aware")
MERGE_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
SAMPLE_COUNT = 50000


def load_evaluator():
    spec = importlib.util.spec_from_file_location("deme_formal_evaluator", EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load existing DeMe evaluator: {EVALUATOR}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=ARM_NAMES, required=True)
    args = parser.parse_args()
    run_root = EXPERIMENT / f"common_seed_{args.seed}"
    allocation_path = run_root / "evaluation" / "allocation.json"
    allocation = json.loads(allocation_path.read_text())
    if allocation.get("status") != "locked_before_final_fid":
        raise RuntimeError(f"Allocation decision is not locked: {allocation_path}")
    if allocation.get("final_50k_fid_not_read") is not True:
        raise RuntimeError("Refusing evaluation because final FID appears to have been read before locking")
    targets = allocation["arms"][args.arm]["final_branch_updates"]
    checkpoints = []
    checkpoint_records = []
    for branch, target in enumerate(targets):
        path = run_root / "arms" / args.arm / f"branch_{branch:02d}" / "output" / f"checkpoint-{target}" / "unet_ema_lora" / "diffusion_pytorch_model.bin"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        checkpoints.append(path)
        checkpoint_records.append({"path": str(path.resolve()), "sha256": None})

    output_root = run_root / "arms" / args.arm / "evaluation"
    output_root.mkdir(parents=True, exist_ok=True)
    result_path = output_root / "fid_50k.json"
    if result_path.is_file():
        previous = json.loads(result_path.read_text())
        if previous.get("status") == "completed":
            module = load_evaluator()
            current_hashes = [module.sha256(path) for path in checkpoints]
            if current_hashes == previous.get("branch_checkpoint_sha256"):
                print(json.dumps({"status": "already_completed", "result": str(result_path), "fid_50k": previous["fid_50k"]}), flush=True)
                return
            raise RuntimeError(f"Completed FID result is bound to different checkpoints: {result_path}")

    module = load_evaluator()
    if not module.torch.cuda.is_available() or module.torch.cuda.device_count() != 1:
        raise RuntimeError("Evaluation requires exactly the authorized CUDA device")
    if module.torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected CUDA device: {module.torch.cuda.get_device_name(0)}")
    device = module.torch.device("cuda:0")
    reference_mean, reference_cov, reference_stats = module.ensure_reference_stats(device)
    sample_seed = 20261401 + (args.seed - 20261031)
    merged_path = module.merge_candidate(MERGE_WEIGHTS, checkpoints, output_root / "merge")
    formula_error = module.validate_final_merge(MERGE_WEIGHTS, checkpoints, merged_path)
    sample_dir = output_root / f"samples_50k_seed{sample_seed}"
    start = time.time()
    module.generate_samples(merged_path, sample_dir, SAMPLE_COUNT, sample_seed, device)
    fid = module.fid_for_samples(sample_dir, reference_mean, reference_cov, device)
    for record, path in zip(checkpoint_records, checkpoints):
        record["sha256"] = module.sha256(path)
    result = {
        "status": "completed",
        "training_seed": args.seed,
        "allocation_arm": args.arm,
        "updates_per_branch": targets,
        "merge_weights": list(MERGE_WEIGHTS),
        "merge_formula": "theta_0 + sum_i 0.25 * (theta_i - theta_0)",
        "merge_formula_max_abs_error": formula_error,
        "samples": SAMPLE_COUNT,
        "ddim_steps": module.DDIM_STEPS,
        "sample_seed": sample_seed,
        "fid_50k": fid,
        "reference_stats": str(reference_stats.resolve()),
        "branch_checkpoints": checkpoint_records,
        "merged_weights": str(merged_path.resolve()),
        "merged_sha256": module.sha256(merged_path),
        "samples_dir": str(sample_dir.resolve()),
        "gpu_uuid": module.GPU_UUID,
        "gpu_name": module.torch.cuda.get_device_name(0),
        "evaluation_elapsed_wall_seconds_including_merge": time.time() - start,
    }
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(result_path)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
