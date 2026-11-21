#!/usr/bin/env python3
"""Evaluate the two preregistered Min-SNR-5 merge models under P50."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import torch
from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline

ROOT = Path(__file__).resolve().parents[3]
P15 = ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
P11_SCRIPT = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_sampling.py"
EMA_BASE = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base"

def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

spec = importlib.util.spec_from_file_location("p11_p50_eval", P11_SCRIPT)
os.environ.setdefault("TORCH_HOME", str(P15 / "runs/torch_cache"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.P11_RUN = P15 / "runs"
module.ev.RUN_ROOT = P15 / "runs"
module.ev.EVAL_ROOT = P15 / "runs/evaluations"
module.EMA_BASE = EMA_BASE
module.P11_RUN.mkdir(parents=True, exist_ok=True)

def load_p50_pipe(model_kind, scale, protocol, device):
    if model_kind == "raw":
        unet = DDPMPipeline.from_pretrained(str(EMA_BASE), local_files_only=True).unet
    else:
        registry = json.loads((module.P11_RUN / "merge_models/merge_registry.json").read_text())
        checkpoint = Path(registry["ema"][scale]["model_checkpoint"])
        unet = torch.load(checkpoint, map_location="cpu")
    unet.eval()
    # P10/P11 P50 uses the base's root scheduler_config.json (not the P100
    # EMA-source scheduler directory). This is the historical leading DDIM.
    scheduler = DDIMScheduler.from_pretrained(str(EMA_BASE), local_files_only=True)
    pipe = DDIMPipeline(unet=unet, scheduler=scheduler).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler.set_timesteps(50, device=device)
    return pipe

module.load_pipe = load_p50_pipe
parser = argparse.ArgumentParser()
parser.add_argument("--scale", required=True, choices=["0.5", "1.0"])
parser.add_argument("--count", type=int, default=50000)
parser.add_argument("--seed", type=int, default=20261024)
args = parser.parse_args()
if args.count != 50000 or args.seed != 20261024:
    raise ValueError("P15 Min-SNR P50 cells are fixed to 50K and seed 20261024")
result = module.run_evaluation("scale", args.scale, "P50", args.count, args.seed)
name = result["task"]
out = P15 / "runs/evaluations" / name / "result.json"
result["p15_job"] = "Min-SNR-5-DeMe P50"
result["p15_sampling_wrapper"] = str(Path(__file__).resolve())
result["p15_sampling_wrapper_sha256"] = sha(Path(__file__).resolve())
result["sampler_source_sha256"] = sha(Path(__file__).resolve())
result["sampler_description"] = "P50 leading 50-step DDIM; historical EMA base scheduler; P11 fixed-bank evaluator with P15 base-loader correction"
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
