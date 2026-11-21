#!/usr/bin/env bash
set -euo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
BASE="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
EXP="$BASE/runs/ma_ba_online_allocation_20261024"
SEED=20261031
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
PATCH="$ROOT/deliverables/P06_20261020_01/source/patched"
RUNTIME="$BASE/runs/formal_baseline_20261022/runtime"
RUN_ROOT="$EXP/common_seed_$SEED"
SCRIPT="$EXP/evaluate_allocation_arm.py"
EVAL_LOG="$RUN_ROOT/arms/evaluation_sequence.log"

while ! rg -q "all four seed-$SEED allocation arms completed" "$RUN_ROOT/arms/sequence.log" 2>/dev/null; do
  sleep 60
done

for arm in equal fixed_skew local_loss merge_aware; do
  arm_root="$RUN_ROOT/arms/$arm"
  result="$arm_root/evaluation/fid_50k.json"
  if [ -s "$result" ] && rg -q '"status": "completed"' "$result"; then
    printf '%s existing completed result: %s.\n' "$(date -Is)" "$result" >> "$EVAL_LOG"
    continue
  fi
  while :; do
    free_mib=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free_mib" -ge 4000 ]; then break; fi
    printf '%s waiting for authorized GPU memory: %s MiB free.\n' "$(date -Is)" "$free_mib" >> "$EVAL_LOG"
    sleep 60
  done
  mkdir -p "$arm_root/evaluation/profiles"
  profile="$arm_root/evaluation/profiles/fid_50k"
  started_epoch=$(date +%s)
  started_utc=$(date -Is)
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH:$RUNTIME" "$PYTHON" "$SCRIPT" --seed "$SEED" --arm "$arm" > "$profile.log" 2>&1 &
  eval_pid=$!
  (
    while kill -0 "$eval_pid" 2>/dev/null; do
      nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -c 10 2>/dev/null | awk -v pid="$eval_pid" '/^#/ || NF < 5 { next } $2 == pid { printf "%d,%s,%s,%s\n", systime(), $2, $4, $5; fflush() }'
    done
  ) > "$profile.pmon.csv" &
  pmon_pid=$!
  (
    while kill -0 "$eval_pid" 2>/dev/null; do
      timestamp=$(date -Is)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F '[, ]+' -v pid="$eval_pid" -v ts="$timestamp" '$1 == pid { print ts ",pid=" $1 ",used_memory_mib=" $2 }' >> "$profile.memory.csv"
      sleep 30
    done
  ) &
  memory_monitor_pid=$!
  if wait "$eval_pid"; then eval_status=0; else eval_status=$?; fi
  wait "$pmon_pid" 2>/dev/null || true
  wait "$memory_monitor_pid" 2>/dev/null || true
  finished_utc=$(date -Is)
  elapsed_seconds=$(( $(date +%s) - started_epoch ))
  printf 'started_utc=%s\nfinished_utc=%s\nelapsed_wall_seconds=%s\nexit_status=%s\n' "$started_utc" "$finished_utc" "$elapsed_seconds" "$eval_status" > "$profile.time.txt"
  if [ "$eval_status" -ne 0 ]; then
    printf '%s failed arm=%s exit=%s; see %s.log.\n' "$(date -Is)" "$arm" "$eval_status" "$profile" >> "$EVAL_LOG"
    exit "$eval_status"
  fi
  printf '%s completed arm=%s.\n' "$(date -Is)" "$arm" >> "$EVAL_LOG"
done

"$PYTHON" - "$RUN_ROOT" "$SEED" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
seed = int(sys.argv[2])
arms = ("equal", "fixed_skew", "local_loss", "merge_aware")
results = {arm: json.loads((root / "arms" / arm / "evaluation" / "fid_50k.json").read_text()) for arm in arms}
baseline = results["equal"]["fid_50k"]
summary = {
    "status": "completed",
    "training_seed": seed,
    "interpretation": "single-seed exploratory comparison; not a statistical claim",
    "fid_50k_by_arm": {arm: results[arm]["fid_50k"] for arm in arms},
    "delta_fid_vs_equal": {arm: results[arm]["fid_50k"] - baseline for arm in arms},
    "updates_per_branch": {arm: results[arm]["updates_per_branch"] for arm in arms},
    "merge_weights": results["equal"]["merge_weights"],
    "shared_sample_seed": results["equal"]["sample_seed"],
    "source_results": {arm: str((root / "arms" / arm / "evaluation" / "fid_50k.json").resolve()) for arm in arms},
}
path = root / "arms" / "allocation_comparison.json"
path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

printf '%s all four arm FID-50K evaluations completed.\n' "$(date -Is)" >> "$EVAL_LOG"
