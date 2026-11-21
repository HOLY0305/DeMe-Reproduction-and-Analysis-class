#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
P11="$ROOT/deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
SCRIPT="$P11/scripts/run_p11_sampling.py"
LOG="$P11/runs/corrected_p100_exploration.log"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$ROOT/deliverables/P06_20261020_01/source/patched${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -u "$SCRIPT" evaluate --model-kind raw --protocol P100_corrected --count 4992 --seed 20261109 2>&1 | tee -a "$LOG"
"$PYTHON" -u "$SCRIPT" evaluate --model-kind scale --scale 1.0 --protocol P100_corrected --count 4992 --seed 20261109 2>&1 | tee -a "$LOG"
"$PYTHON" -u "$SCRIPT" evaluate --model-kind scale --scale 0.75 --protocol P100_corrected --count 4992 --seed 20261109 2>&1 | tee -a "$LOG"
