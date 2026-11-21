#!/usr/bin/env bash
set -euo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
RUN_ROOT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/ma_ba_online_allocation_20261024/common_seed_20261031"
PROFILE_ROOT="$RUN_ROOT/evaluation_profiles"
LOCAL_SCRIPT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/scripts/heldout_checkpoint_loss.py"
MERGE_SCRIPT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/merge_utility_calibration_20261024.py"
PLANNER_SCRIPT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/ma_ba_online_allocation_20261024/plan_allocations.py"
PATCH_DIR="$ROOT/deliverables/P06_20261020_01/source/patched"
BASELINE_RUN_ROOT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022"
mkdir -p "$PROFILE_ROOT"

while ! rg -q 'all common-prefix branches completed' "$RUN_ROOT/sequence.log" 2>/dev/null; do
  if rg -q 'did not produce|exited without final|output already exists' "$RUN_ROOT/sequence.log" 2>/dev/null; then
    printf '%s common-prefix sequence reported an error; signal probes not started.\n' "$(date -Is)" >> "$PROFILE_ROOT/sequence.log"
    exit 1
  fi
  sleep 60
done

wait_for_gpu_memory() {
  local free_mib
  while :; do
    free_mib=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free_mib" -ge 4000 ]; then
      printf '%s authorized GPU memory ready: %s MiB free.\n' "$(date -Is)" "$free_mib" >> "$PROFILE_ROOT/sequence.log"
      return
    fi
    printf '%s waiting for authorized GPU memory: %s MiB free.\n' "$(date -Is)" "$free_mib" >> "$PROFILE_ROOT/sequence.log"
    sleep 60
  done
}

run_profiled() {
  local label="$1"
  local pmon_samples="$2"
  shift 2
  local started_epoch started_utc finished_utc elapsed_seconds eval_pid eval_status
  started_epoch=$(date +%s)
  started_utc=$(date -Is)
  "$@" > "$PROFILE_ROOT/$label.log" 2>&1 &
  eval_pid=$!
  (
    while kill -0 "$eval_pid" 2>/dev/null; do
      nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -c 10 2>/dev/null | awk -v pid="$eval_pid" '/^#/ || NF < 5 { next } $2 == pid { printf "%d,%s,%s,%s\n", systime(), $2, $4, $5; fflush() }'
    done
  ) > "$PROFILE_ROOT/$label.pmon.csv" &
  local pmon_monitor_pid=$!
  (
    while kill -0 "$eval_pid" 2>/dev/null; do
      local timestamp
      timestamp=$(date -Is)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F '[, ]+' -v pid="$eval_pid" -v ts="$timestamp" '$1 == pid { print ts ",pid=" $1 ",used_memory_mib=" $2 }' >> "$PROFILE_ROOT/$label.memory.csv"
      sleep 30
    done
  ) &
  local memory_monitor_pid=$!
  if wait "$eval_pid"; then eval_status=0; else eval_status=$?; fi
  wait "$pmon_monitor_pid" 2>/dev/null || true
  wait "$memory_monitor_pid" || true
  finished_utc=$(date -Is)
  elapsed_seconds=$(( $(date +%s) - started_epoch ))
  printf 'started_utc=%s\nfinished_utc=%s\nelapsed_wall_seconds=%s\nexit_status=%s\n' "$started_utc" "$finished_utc" "$elapsed_seconds" "$eval_status" > "$PROFILE_ROOT/$label.time.txt"
  if [ "$eval_status" -ne 0 ]; then
    printf '%s failed; inspect %s/%s.log.\n' "$(date -Is)" "$PROFILE_ROOT" "$label" >> "$PROFILE_ROOT/sequence.log"
    exit "$eval_status"
  fi
}

wait_for_gpu_memory
run_profiled local_probe_a 1000 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH_DIR" "$PYTHON" "$LOCAL_SCRIPT" --run-root "$RUN_ROOT" --output-dir "$RUN_ROOT/evaluation/local_loss_20261301" --noise-seed 20261301 --cost-measure sm-active
wait_for_gpu_memory
run_profiled local_probe_b 1000 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH_DIR" "$PYTHON" "$LOCAL_SCRIPT" --run-root "$RUN_ROOT" --output-dir "$RUN_ROOT/evaluation/local_loss_20261302" --noise-seed 20261302 --cost-measure sm-active
wait_for_gpu_memory
run_profiled merge_proxy 7000 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH_DIR:$BASELINE_RUN_ROOT" "$PYTHON" "$MERGE_SCRIPT" --run-root "$RUN_ROOT" --output-root "$RUN_ROOT/evaluation/merge_utility_20261031" --samples-per-bank 2048 --bank-seeds 20261351 20261352 --cost-measure sm-active
"$PYTHON" "$PLANNER_SCRIPT" --run-root "$RUN_ROOT" --seed 20261031 > "$PROFILE_ROOT/allocation_planner.log" 2>&1
printf '%s all seed-20261031 utility probes completed.\n' "$(date -Is)" >> "$PROFILE_ROOT/sequence.log"
