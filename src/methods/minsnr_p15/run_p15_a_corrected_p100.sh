#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
P15="$ROOT/deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
SCRIPT="$P15/scripts/run_p15_corrected_p100.py"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
LOG="$P15/runs/p15_corrected_p100_sequence.log"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$ROOT/deliverables/P06_20261020_01/source/patched${PYTHONPATH:+:$PYTHONPATH}"

for job in A1_nonema_raw A2_nonema_equal A3_ema_scale0p5; do
  free_mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
  [[ "$free_mib" =~ ^[0-9]+$ ]] || { echo "Cannot read GPU memory" >&2; exit 2; }
  if (( free_mib < 4000 )); then
    echo "Authorized V100 free memory is ${free_mib} MiB (<4000); stop before loading a model." >&2
    exit 3
  fi
  echo "[$(date -Is)] start $job; GPU free=${free_mib} MiB" | tee -a "$LOG"
  "$PYTHON" -u "$SCRIPT" --job "$job" --count 50000 --seed 20261024 2>&1 | tee -a "$LOG"
done
echo "[$(date -Is)] all P15 corrected P100 evaluations completed" | tee -a "$LOG"
