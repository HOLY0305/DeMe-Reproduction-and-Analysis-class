# P10 Base-Model Sensitivity artifact index

## Outcome

The four-cell 50K FID matrix is complete. Equal-merge DeMe changes FID by −3.722618/−1.775757 on Google non-EMA under P50/P100, and by −0.419653/+0.337871 on VainF EMA. The recommended research gate is **NARROW**: the observed DeMe gain depends on the fixed base/protocol combination, but the run contains one training trajectory per base and P100 retains the known nine transition-index mismatches. See the matrix and decision documents below.

## Read in order

1. [`01_BASE_AND_PROTOCOL_REGISTRY.md`](01_BASE_AND_PROTOCOL_REGISTRY.md) — frozen Google non-EMA and VainF EMA identities, protocols, and target matrix.
2. [`02_EMA_FULL_DEME_TRAINING.md`](02_EMA_FULL_DEME_TRAINING.md) — EMA base conversion, preflight, four-branch training and checkpoint evidence.
3. [`03_TWO_BASE_FID_MATRIX.md`](03_TWO_BASE_FID_MATRIX.md) — all four base/protocol cells, raw JSON links, hashes, noise pairing and cost.
4. [`04_BASE_SENSITIVITY_RESEARCH_DECISION.md`](04_BASE_SENSITIVITY_RESEARCH_DECISION.md) — DeMe gain deltas, limits of inference and the P10 research gate.

## New scripts and assets

- `../scripts/prepare_ema_base.py` — strict tensor-name mapping and P10 EMA base snapshot creation.
- `../scripts/run_ema_full_deme.sh` — B0→B3 sequential, resumable full DeMe training on the authorized GPU0.
- `../scripts/evaluate_missing_cells.py` and `../scripts/evaluate_missing_equal_cells.sh` — only the four missing Equal-merge 50K cells; P50 and P100 remain separate fixed protocols.
- `../assets/ema_converted_base/p10_base_manifest.json` — checkpoint lineage, hashes, strict load/reload, projection identity and parameter counts.

## Original run evidence

- Formal EMA-base training: `../runs/ema_full_finetune_baseline/` (per-branch `status.txt`, exact `command.txt`, `train.log`, GPU records, source/config hashes, and checkpoints).
- Minimal preflight: `../runs/preflight_ema_full/branch_00/` (2 real effective updates, gradient/update evidence, EMA checkpoint, peak memory).
- New 50K evaluations: `../runs/ema_full_finetune_baseline/evaluation/<cell>/` (result JSON, exact noise hashes, sample PNGs, per-cell logs and merge weights). Large PNGs and weights remain at these Linux paths and are not copied into the acceptance directory.
- Reused raw/equal FID results are linked in `03_TWO_BASE_FID_MATRIX.md`; P7–P9 results remain in their original directories.

## Resource boundary

Only Tesla V100 GPU0, UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`, is authorized for P10. The runner checks its available memory before each branch/cell and waits if the existing shared workload leaves less than 4,000 MiB. It never stops or alters another process and does not switch GPUs.
