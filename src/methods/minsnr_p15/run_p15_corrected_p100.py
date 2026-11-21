#!/usr/bin/env python3
"""Run only the three fixed P15 corrected-P100 FID-50K cells.

Sampling/update math is imported unchanged from the P11 corrected evaluator.
This wrapper changes only the model/base registry and output directory so
historical P7-P14 evidence remains untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P15 = ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
P15_RUNS = P15 / "runs"
P11_SCRIPT = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_sampling.py"
NONEMA_BASE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
EMA_BASE = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base"
NONEMA_EQUAL = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/evaluation/nonema_deme_equal_p100/result.json"
EMA_S05 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_p11():
    os.environ.setdefault("TORCH_HOME", str(P15_RUNS / "torch_cache"))
    spec = importlib.util.spec_from_file_location("p11_corrected_sampler", P11_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import P11 sampler: {P11_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(job: str, count: int, seed: int):
    wrapper_path = Path(__file__).resolve()
    wrapper_sha_at_launch = sha256(wrapper_path)
    module = load_p11()
    module.P11_RUN = P15_RUNS
    module.P11_RUN.mkdir(parents=True, exist_ok=True)
    module.ev.RUN_ROOT = P15_RUNS
    module.ev.EVAL_ROOT = P15_RUNS / "evaluations"
    registry_dir = P15_RUNS / "merge_models"
    registry_dir.mkdir(parents=True, exist_ok=True)

    if job == "A1_nonema_raw":
        base, model_kind, scale, checkpoint = NONEMA_BASE, "raw", None, NONEMA_BASE / "diffusion_pytorch_model.safetensors"
    elif job == "A2_nonema_equal":
        base, model_kind, scale = NONEMA_BASE, "scale", "1.0"
        old = json.loads(NONEMA_EQUAL.read_text())
        checkpoint = Path(old["model_checkpoint"])
    elif job == "A3_ema_scale0p5":
        base, model_kind, scale, checkpoint = EMA_BASE, "scale", "0.5", EMA_S05
    else:
        raise ValueError(job)

    if not base.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError(f"Missing fixed P15 asset for {job}: base={base}, checkpoint={checkpoint}")
    if model_kind == "scale":
        registry = {"ema": {scale: {"model_checkpoint": str(checkpoint.resolve())}}}
        (registry_dir / "merge_registry.json").write_text(json.dumps(registry, indent=2) + "\n")

    module.EMA_BASE = base
    module.ev.MODEL_DIR = base
    module.raw_ema_weight_path = lambda: checkpoint
    result = module.run_evaluation(model_kind, scale, "P100_corrected", count, seed)
    out = P15_RUNS / "evaluations" / result["task"] / "result.json"
    result["p15_job"] = job
    result["base_model_dir"] = str(base.resolve())
    result.pop("p10_ema_base_sha256", None)
    result["base_model_weight_sha256"] = sha256(
        base / ("diffusion_pytorch_model.safetensors" if (base / "diffusion_pytorch_model.safetensors").is_file() else "diffusion_pytorch_model.bin")
    )
    result["model_checkpoint_sha256_verified"] = sha256(checkpoint)
    result["base_scheduler_config_sha256"] = sha256(base / "scheduler_config.json")
    result["scheduler_compatibility_note"] = (
        "P100 corrected uses the P11 fixed EMA-source DDIMScheduler; Google and EMA scheduler beta/prediction/clip fields are numerically compatible."
    )
    result["p11_sampler_source"] = str(P11_SCRIPT.resolve())
    result["p11_sampler_source_sha256"] = sha256(P11_SCRIPT)
    result["p15_wrapper_source"] = str(wrapper_path)
    result["p15_wrapper_source_sha256"] = wrapper_sha_at_launch
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, choices=["A1_nonema_raw", "A2_nonema_equal", "A3_ema_scale0p5"])
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20261024)
    args = parser.parse_args()
    if args.count != 50_000 or args.seed != 20261024:
        raise ValueError("P15 A cells are fixed to count=50000 and seed=20261024")
    run(args.job, args.count, args.seed)


if __name__ == "__main__":
    main()
