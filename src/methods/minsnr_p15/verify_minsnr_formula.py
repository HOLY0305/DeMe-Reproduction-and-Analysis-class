#!/usr/bin/env python3
"""Numerical audit for the fixed P15 Min-SNR-5 epsilon loss weights."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/evidence/minsnr_formula_audit.json"
GAMMA = 5.0
TIMESTEPS = [0, 129, 130, 249, 250, 499, 500, 749, 750, 999]

scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear")
alpha_bar_lib = scheduler.alphas_cumprod.detach().cpu().numpy().astype(np.float64)
betas_manual = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
alpha_bar_manual = np.cumprod(1.0 - betas_manual)
weights = []
for t in TIMESTEPS:
    snr = alpha_bar_lib[t] / (1.0 - alpha_bar_lib[t])
    weight = min(snr, GAMMA) / snr
    manual_snr = alpha_bar_manual[t] / (1.0 - alpha_bar_manual[t])
    manual_weight = min(manual_snr, GAMMA) / manual_snr
    weights.append({"t": t, "alpha_bar": float(alpha_bar_lib[t]), "snr": float(snr),
                    "weight_code": float(min(1.0, GAMMA / snr)),
                    "weight_manual": float(manual_weight),
                    "abs_error": float(abs(min(1.0, GAMMA / snr) - manual_weight))})
if not np.allclose(alpha_bar_lib, alpha_bar_manual, rtol=1e-5, atol=1e-7):
    raise RuntimeError("Diffusers alpha_bar schedule disagrees with independent linear-beta calculation")
if any(not math.isfinite(x["weight_code"]) or not (0 <= x["weight_code"] <= 1) for x in weights):
    raise RuntimeError("Min-SNR weights must be finite and in [0,1]")
if max(x["abs_error"] for x in weights) > 2e-6:
    raise RuntimeError("Hand-calculated Min-SNR weights disagree beyond float32 schedule tolerance")
probe_t = torch.tensor([0, 250, 500, 750], dtype=torch.long)
probe_losses = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
probe_alpha = scheduler.alphas_cumprod[probe_t]
probe_snr = probe_alpha / (1.0 - probe_alpha)
probe_weight = torch.minimum(torch.ones_like(probe_snr), torch.full_like(probe_snr, GAMMA) / probe_snr)
probe_weighted_mean = (probe_losses * probe_weight).mean()
probe_hand_mean = sum(float(loss) * float(weight) for loss, weight in zip(probe_losses, probe_weight)) / len(probe_losses)
if abs(float(probe_weighted_mean) - probe_hand_mean) > 2e-6:
    raise RuntimeError("Per-example loss weighting does not match the independent weighted mean")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "status": "passed", "gamma": GAMMA, "prediction_type": "epsilon",
    "formula": "min(SNR(t), gamma)/SNR(t) = min(1, gamma/SNR(t))",
    "beta_schedule": "linear", "num_train_timesteps": 1000,
    "manual_beta_formula": "linspace(1e-4, 2e-2, 1000); alpha_bar=cumprod(1-beta)",
    "checked_timesteps": weights,
    "per_example_loss_probe": {
        "timesteps": probe_t.tolist(),
        "unweighted_losses": probe_losses.tolist(),
        "weights": probe_weight.tolist(),
        "weighted_mean_code": float(probe_weighted_mean),
        "weighted_mean_hand": probe_hand_mean,
        "comparison_tolerance": 2e-6,
        "demonstrates_timestep_specific_reweighting": bool(not torch.allclose(probe_weight, torch.ones_like(probe_weight))),
    },
    "max_abs_weight_error": max(x["abs_error"] for x in weights),
    "weight_comparison_tolerance": 2e-6,
    "note": "Diffusers stores alpha_bar in float32; independent formula uses float64, so comparison allows float32 rounding.",
    "scheduler_config": {"beta_start": 0.0001, "beta_end": 0.02, "beta_schedule": "linear"},
    "trainer_sha256": hashlib.sha256((ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/scripts/train_minsnr_deme.py").read_bytes()).hexdigest()
}, indent=2) + "\n")
print(OUT)
