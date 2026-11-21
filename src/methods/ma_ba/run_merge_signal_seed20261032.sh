#!/usr/bin/env bash
set -euo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
BASE="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
EXP="$BASE/runs/ma_ba_online_allocation_20261024"
RUN_ROOT="$EXP/common_seed_20261032"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
PATCH="$ROOT/deliverables/P06_20261020_01/source/patched"
RUNTIME="$BASE/runs/formal_baseline_20261022/runtime"
CALIBRATOR="$BASE/runs/formal_baseline_20261022/evaluation/merge_utility_calibration_20261024.py"
OUTPUT="$RUN_ROOT/evaluation/merge_utility_seed20261032"

mkdir -p "$RUN_ROOT/evaluation_profiles"
while [ ! -s "$RUN_ROOT/common_prefix.status" ]; do
  if rg -q 'failed seed=20261032|final checkpoint missing|did not produce' "$RUN_ROOT/sequence.log" 2>/dev/null; then
    printf '%s common-prefix failed; signal calibration will not run.\n' "$(date -Is)" >> "$RUN_ROOT/evaluation_profiles/merge_signal.log"
    exit 1
  fi
  sleep 60
done

for branch in 00 01 02 03; do
  for step in 8000 10000 12000; do
    f="$RUN_ROOT/branch_$branch/output/checkpoint-$step/unet_ema_lora/diffusion_pytorch_model.bin"
    if [ ! -s "$f" ]; then
      printf '%s missing required checkpoint %s; refusing signal run.\n' "$(date -Is)" "$f" >> "$RUN_ROOT/evaluation_profiles/merge_signal.log"
      exit 1
    fi
  done
done

while :; do
  free_mib=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "$free_mib" -ge 4000 ]; then break; fi
  printf '%s wait for shared GPU0 memory: %s MiB free.\n' "$(date -Is)" "$free_mib" >> "$RUN_ROOT/evaluation_profiles/merge_signal.log"
  sleep 60
done

mkdir -p "$OUTPUT"
start_epoch=$(date +%s)
start_time=$(date -Is)
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH:$RUNTIME" \
  "$PYTHON" "$CALIBRATOR" --run-root "$RUN_ROOT" --output-root "$OUTPUT" \
  --samples-per-bank 2048 --bank-seeds 20261451 20261452 --cost-measure sm-active \
  > "$OUTPUT/run.log" 2>&1 &
eval_pid=$!
(
  while kill -0 "$eval_pid" 2>/dev/null; do
    nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -c 10 2>/dev/null \
      | awk -v pid="$eval_pid" '/^#/ || NF < 5 { next } $2 == pid { printf "%d,%s,%s,%s\n", systime(), $2, $4, $5; fflush() }'
  done
) > "$RUN_ROOT/evaluation_profiles/merge_signal.pmon.csv" &
pmon_pid=$!
(
  while kill -0 "$eval_pid" 2>/dev/null; do
    timestamp=$(date -Is)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
      | awk -F '[, ]+' -v pid="$eval_pid" -v ts="$timestamp" '$1 == pid { print ts ",pid=" $1 ",used_memory_mib=" $2 }' \
      >> "$RUN_ROOT/evaluation_profiles/merge_signal.memory.csv"
    sleep 30
  done
) &
memory_pid=$!

if wait "$eval_pid"; then status=0; else status=$?; fi
wait "$pmon_pid" 2>/dev/null || true
wait "$memory_pid" 2>/dev/null || true
printf 'started_utc=%s\nfinished_utc=%s\nelapsed_wall_seconds=%s\nexit_status=%s\n' \
  "$start_time" "$(date -Is)" "$(( $(date +%s) - start_epoch ))" "$status" \
  > "$RUN_ROOT/evaluation_profiles/merge_signal.time.txt"
exit "$status"
