#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
P10="$ROOT/deliverables/DEME_BASE_SENSITIVITY_20261108"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
SCRIPT="$P10/scripts/evaluate_missing_cells.py"
LOG="$P10/runs/ema_full_finetune_baseline/evaluation_sequence.log"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$ROOT/deliverables/P06_20261020_01/source/patched${PYTHONPATH:+:$PYTHONPATH}"
for task in ema_deme_equal_p50 ema_deme_equal_p100 nonema_raw_p100 nonema_deme_equal_p100; do
  echo "Starting fixed P10 evaluation cell: $task"
  "$PYTHON" -u "$SCRIPT" --task "$task" 2>&1 | tee -a "$LOG"
done
