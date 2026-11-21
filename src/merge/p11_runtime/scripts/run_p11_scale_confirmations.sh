#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
P11="$ROOT/deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
SCRIPT="$P11/scripts/run_p11_sampling.py"
LOG="$P11/runs/scale_confirmation_50k.log"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$ROOT/deliverables/P06_20261020_01/source/patched${PYTHONPATH:+:$PYTHONPATH}"
# Only the two candidates selected by the pre-registered 4,992-sample rule.
"$PYTHON" -u "$SCRIPT" evaluate --model-kind scale --scale 0.5 --protocol P50 --count 50000 --seed 20261024 2>&1 | tee -a "$LOG"
"$PYTHON" -u "$SCRIPT" evaluate --model-kind scale --scale 0.75 --protocol P100_legacy --count 50000 --seed 20261024 2>&1 | tee -a "$LOG"
