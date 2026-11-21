#!/usr/bin/env python3
"""One fixed P50 FID-50K evaluation for P17 variant A or B."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p17_common as c

import torch
from diffusers import DDIMPipeline, DDIMScheduler


def load_p11_module():
    script = c.P11 / "scripts/run_p11_sampling.py"
    spec = importlib.util.spec_from_file_location("p17_fixed_p11_evaluator", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import frozen P11 evaluator {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("A", "B"), required=True)
    args = parser.parse_args()
    variant = args.variant
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started_perf = time.perf_counter()
    run_root = c.P17 / "runs/evaluation" / ("A_P50" if variant == "A" else "B_P50")
    run_root.mkdir(parents=True, exist_ok=True)
    command = (
        f"/raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/python -u "
        f"{Path(__file__).resolve()} --variant {variant}\n"
    )
    (run_root / "command.txt").write_text(command, encoding="utf-8")
    (run_root / "status.txt").write_text(f"RUNNING variant={variant} started_utc={started_utc}\n", encoding="utf-8")
    try:
        prereg = c.assert_preregistration_frozen()
        evaluation = prereg["evaluation"]
        if evaluation["samples_per_model"] != 50000 or evaluation["num_batches_per_model"] != 3125:
            raise RuntimeError("Frozen P17 P50 count changed")
        if evaluation["noise_seed_rule"] != "20261024 + batch_index":
            raise RuntimeError("Frozen P17 P50 noise seed rule changed")
        training_dir = c.P17 / ("runs/training/A_control" if variant == "A" else "runs/training/B_expertKD")
        summary_path = training_dir / "training_summary.json"
        summary = c.read_json(summary_path)
        if summary.get("status") != "COMPLETE" or summary.get("optimizer_updates") != 2000:
            raise RuntimeError(f"P17 {variant} final 2,000-update checkpoint is not complete")
        checkpoint = Path(summary["final_checkpoint"]["path"])
        checkpoint_sha = c.sha256_file(checkpoint)
        if checkpoint_sha != summary["final_checkpoint"]["sha256"]:
            raise RuntimeError("P17 final Student checkpoint SHA mismatch")
        if c.sha256_file(c.REFERENCE) != evaluation["fid_reference_sha256"]:
            raise RuntimeError("P50 FID reference SHA does not match preregistration")
        historical = c.read_json(c.P11_BASELINE_RESULT)
        historical_noise_path = Path(historical["noise_hashes"])
        historical_noise = c.read_json(historical_noise_path)["noise_sha256_by_batch"]
        if len(historical_noise) != 3125:
            raise RuntimeError("Historical P11 noise bank does not have 3,125 batches")

        module = load_p11_module()
        module.P11_RUN = run_root
        module.ev.RUN_ROOT = run_root
        module.ev.EVAL_ROOT = run_root / "evaluations"
        module.EMA_BASE = c.BASE_DIR
        module.scale_model_path = lambda scale: checkpoint
        module.P11_RUN.mkdir(parents=True, exist_ok=True)
        gpu_before_noise_probe = module.gpu_status()
        module.ev.wait_for_memory(4000)
        if gpu_before_noise_probe["uuid"] != c.GPU_UUID:
            raise RuntimeError(f"P50 noise-bank preflight reached the wrong GPU: {gpu_before_noise_probe}")
        device = torch.device("cuda:0")
        expected_p50_noise = {}
        for batch_index in range(3125):
            generator = torch.Generator(device=device).manual_seed(20261024 + batch_index)
            expected_p50_noise[str(batch_index)] = module.expected_noise_hash(generator, device)
        preflight_mismatches = [
            key for key in sorted(historical_noise, key=int)
            if expected_p50_noise[key] != historical_noise[key]
        ]
        noise_preflight = {
            "variant": variant, "batches": len(expected_p50_noise),
            "historical_batches": len(historical_noise),
            "exact_matches": len(expected_p50_noise) - len(preflight_mismatches),
            "mismatching_batches": preflight_mismatches,
            "all_expected_initial_noise_hashes_match_historical": len(preflight_mismatches) == 0,
            "gpu_before_probe": gpu_before_noise_probe,
            "noise_seed_rule": "20261024 + batch_index",
        }
        c.write_json(run_root / "noise_bank_preflight.json", noise_preflight)
        if preflight_mismatches:
            raise RuntimeError(f"P17 expected P50 noise differs from historical bank at {len(preflight_mismatches)} batches")

        def load_fixed_p50_pipe(model_kind, scale, protocol, device):
            if model_kind != "scale" or scale != "0.5" or protocol != "P50":
                raise RuntimeError("P17 evaluator wrapper only permits the preregistered Student P50 cell")
            unet = torch.load(checkpoint, map_location="cpu")
            if not isinstance(unet, torch.nn.Module) or len(unet.adapter_list) != 9:
                raise RuntimeError("P17 final checkpoint is not the complete single Student U-Net")
            unet.eval()
            scheduler = DDIMScheduler.from_pretrained(str(c.BASE_DIR), local_files_only=True)
            pipe = DDIMPipeline(unet=unet, scheduler=scheduler).to(device)
            pipe.set_progress_bar_config(disable=True)
            pipe.scheduler.set_timesteps(50, device=device)
            if pipe.scheduler.config.prediction_type != "epsilon" or len(pipe.scheduler.timesteps) != 50:
                raise RuntimeError("P17 P50 scheduler is not the fixed 50-step epsilon DDIM")
            return pipe

        module.load_pipe = load_fixed_p50_pipe
        result = module.run_evaluation("scale", "0.5", "P50", 50000, 20261024)
        noise_path = Path(result["noise_hashes"])
        actual_noise = c.read_json(noise_path)["noise_sha256_by_batch"]
        if len(actual_noise) != 3125 or set(actual_noise) != set(historical_noise):
            raise RuntimeError("P17 generated noise bank does not contain exactly the historical 3,125 batches")
        mismatches = [key for key in sorted(historical_noise, key=int) if actual_noise[key] != historical_noise[key]]
        pairing = {
            "variant": variant, "historical_model": "P11 EMA DeMe s=0.5",
            "historical_result_path": str(c.P11_BASELINE_RESULT.resolve()),
            "historical_noise_hashes_path": str(historical_noise_path.resolve()),
            "historical_noise_hashes_file_sha256": c.sha256_file(historical_noise_path),
            "p17_noise_hashes_path": str(noise_path.resolve()),
            "p17_noise_hashes_file_sha256": c.sha256_file(noise_path),
            "historical_batches": len(historical_noise), "p17_batches": len(actual_noise),
            "exact_matching_batches": len(actual_noise) - len(mismatches),
            "mismatching_batches": mismatches,
            "all_3125_initial_noise_hashes_exact_match": len(mismatches) == 0,
        }
        if mismatches:
            raise RuntimeError(f"P17 P50 noise bank differs from historical P11 at {len(mismatches)} batches")

        result_path = Path(result["samples_dir"]).parent / "result.json"
        result.update({
            "p17_variant": variant,
            "p17_protocol_id": prereg["protocol_id"],
            "p17_training_summary_path": str(summary_path.resolve()),
            "p17_training_summary_sha256": c.sha256_file(summary_path),
            "model_checkpoint": str(checkpoint.resolve()),
            "model_sha256": checkpoint_sha,
            "p17_model_state_digest": summary["final_checkpoint"]["model_state_digest"],
            "p17_sampling_wrapper": str(Path(__file__).resolve()),
            "p17_sampling_wrapper_sha256": c.sha256_file(Path(__file__).resolve()),
            "p11_evaluator_path": str((c.P11 / "scripts/run_p11_sampling.py").resolve()),
            "p11_evaluator_sha256": c.sha256_file(c.P11 / "scripts/run_p11_sampling.py"),
            "p10_fid_helper_path": str((c.EXPERIMENT / "runs/formal_baseline_20261022/evaluate_and_merge.py").resolve()),
            "p10_fid_helper_sha256": c.sha256_file(c.EXPERIMENT / "runs/formal_baseline_20261022/evaluate_and_merge.py"),
            "p15_loader_reference_path": str((c.P15 / "scripts/run_p15_minsnr5_p50.py").resolve()),
            "p15_loader_reference_sha256": c.sha256_file(c.P15 / "scripts/run_p15_minsnr5_p50.py"),
            "sampler_description": "P50 leading 50-step DDIM, eta=0, EMA base root scheduler; P11 fixed-bank evaluator and P15 validated base-loader correction",
            "p17_noise_bank_pairing": pairing,
            "p17_evaluation_elapsed_seconds": time.perf_counter() - started_perf,
            "p17_evaluation_started_utc": started_utc,
            "p17_evaluation_completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        c.write_json(result_path, result)
        c.write_json(run_root / "noise_bank_pairing.json", pairing)
        c.write_json(run_root / "fid_result_p17.json", result)
        (run_root / "status.txt").write_text(
            f"COMPLETE variant={variant} samples=50000 batches=3125 fid={float(result['fid']):.12f} "
            f"noise_match=3125/3125 checkpoint_sha256={checkpoint_sha}\n",
            encoding="utf-8",
        )
        print(json.dumps({"variant": variant, "fid": result["fid"], "noise_match": "3125/3125",
                          "checkpoint_sha256": checkpoint_sha, "result": str(result_path.resolve())}, indent=2), flush=True)
        return 0
    except Exception as exc:
        c.write_json(run_root / "failure.json", {
            "status": "FAIL", "variant": variant,
            "failed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "failure_type": type(exc).__name__, "failure_message": str(exc),
        })
        (run_root / "status.txt").write_text(f"FAIL variant={variant} error={type(exc).__name__}:{exc}\n", encoding="utf-8")
        print(f"P17 FID {variant} FAIL: {type(exc).__name__}: {exc}", flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
