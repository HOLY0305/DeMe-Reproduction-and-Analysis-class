#!/usr/bin/env python3
"""Verify the required P15 50K initial-noise bank pairings."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P15 = ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P8 = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"

def read_bank(path):
    d = json.loads(path.read_text())
    if "protocol_results" in d:
        for entry in d["protocol_results"]:
            if entry.get("name") == "ema_ddim50_50k":
                return entry["initial_noise_sha256_by_batch"]
        raise KeyError(f"ema_ddim50_50k not found in {path}")
    return d.get("noise_sha256_by_batch", d)

def compare(label, left, right):
    a, b = read_bank(left), read_bank(right)
    keys = set(a) & set(b)
    missing = sorted(set(a) ^ set(b))
    mismatch = [k for k in keys if a[k] != b[k]]
    return {
        "comparison": label,
        "left": str(left),
        "right": str(right),
        "left_batches": len(a),
        "right_batches": len(b),
        "matched_batches": len(keys),
        "missing_batch_keys": missing,
        "mismatched_batch_keys": mismatch,
        "exact_match": not missing and not mismatch and len(a) == 3125,
    }

evals = P15 / "runs/evaluations"
cells = {
    "A1": evals / "ema_raw_P100_corrected_confirm50000_seed20261024/noise_bank_hashes.json",
    "A2": evals / "scale_s1p0_P100_corrected_confirm50000_seed20261024/noise_bank_hashes.json",
    "A3": evals / "scale_s0p5_P100_corrected_confirm50000_seed20261024/noise_bank_hashes.json",
    "B1": evals / "scale_s1p0_P50_confirm50000_seed20261024/noise_bank_hashes.json",
    "B2": evals / "scale_s0p5_P50_confirm50000_seed20261024/noise_bank_hashes.json",
}
hist = {
    "ema_raw_p100": P11 / "runs/evaluations/ema_raw_P100_corrected_confirm50000_seed20261024/noise_bank_hashes.json",
    "ema_equal_p100": P11 / "runs/evaluations/scale_s1p0_P100_corrected_confirm50000_seed20261024/noise_bank_hashes.json",
    "ema_scale05_p50": P11 / "runs/evaluations/scale_s0p5_P50_confirm50000_seed20261024/noise_bank_hashes.json",
    "ema_raw_p50": P8 / "验收/sampling_probe/ema50k.json",
    "ema_equal_p50": P10 / "runs/ema_full_finetune_baseline/evaluation/ema_deme_equal_p50/noise_bank_hashes.json",
}
checks = []
for key in ("A1", "A2"):
    checks.append(compare(f"{key} nonEMA corrected-P100 pair", cells[key], cells["A1"] if key == "A2" else cells["A2"]))
checks.extend([
    compare("A3 vs historical EMA Raw corrected P100", cells["A3"], hist["ema_raw_p100"]),
    compare("A3 vs historical EMA Equal corrected P100", cells["A3"], hist["ema_equal_p100"]),
    compare("B1 vs B2 Min-SNR P50 pair", cells["B1"], cells["B2"]),
    compare("B1 vs historical EMA Raw P50", cells["B1"], hist["ema_raw_p50"]),
    compare("B2 vs historical EMA Raw P50", cells["B2"], hist["ema_raw_p50"]),
    compare("B1 vs historical EMA Equal P50", cells["B1"], hist["ema_equal_p50"]),
    compare("B2 vs historical EMA Equal P50", cells["B2"], hist["ema_equal_p50"]),
    compare("B1 vs historical EMA scale0.5 P50", cells["B1"], hist["ema_scale05_p50"]),
    compare("B2 vs historical EMA scale0.5 P50", cells["B2"], hist["ema_scale05_p50"]),
])
report = {"status": "completed" if all(x["exact_match"] for x in checks) else "incomplete_or_mismatch",
          "checks": checks}
out = P15 / "evidence/noise_bank_pairing.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
if report["status"] != "completed":
    raise SystemExit(2)
