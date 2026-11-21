#!/usr/bin/env bash
set -euo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
BASE="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
EXP="$BASE/runs/ma_ba_online_allocation_20261024"
SEED=20261032
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
PATCH="$ROOT/deliverables/P06_20261020_01/source/patched"
RUNTIME="$BASE/runs/formal_baseline_20261022/runtime"
COMMON="$EXP/common_seed_$SEED"
ARM_ROOT="$COMMON/arms"
mkdir -p "$ARM_ROOT"
exec 9>"$ARM_ROOT/evaluation.lock"
flock -n 9 || { echo "$(date -Is) another FID evaluator owns the lock." >> "$ARM_ROOT/evaluation_sequence.log"; exit 0; }

while ! rg -q "both seed-$SEED arms completed" "$ARM_ROOT/sequence.log" 2>/dev/null; do
  if rg -q 'no stable signal|fresh signal unstable|Failed arm=' "$ARM_ROOT/sequence.log" 2>/dev/null; then exit 0; fi
  sleep 60
done

for arm in equal merge_aware; do
  result="$ARM_ROOT/$arm/evaluation/fid_50k.json"
  if [ -s "$result" ] && rg -q '"status": "completed"' "$result"; then continue; fi
  while :; do
    free=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    [ "$free" -ge 4900 ] && break
    echo "$(date -Is) waiting for GPU0: $free MiB free." >> "$ARM_ROOT/evaluation_sequence.log"
    sleep 60
  done
  profile="$ARM_ROOT/$arm/evaluation/profiles/fid_50k"
  mkdir -p "$(dirname "$profile")"
  started=$(date +%s)
  started_iso=$(date -Is)
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH:$RUNTIME" "$PYTHON" "$EXP/evaluate_allocation_arm.py" --seed "$SEED" --arm "$arm" > "$profile.log" 2>&1 &
  evaluator_pid=$!
  (
    while kill -0 "$evaluator_pid" 2>/dev/null; do
      nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -c 10 2>/dev/null | awk -v pid="$evaluator_pid" '/^#/ || NF < 5 { next } $2 == pid { printf "%d,%s,%s,%s\n", systime(), $2, $4, $5; fflush() }'
    done
  ) > "$profile.pmon.csv" &
  pmon_pid=$!
  if wait "$evaluator_pid"; then status=0; else status=$?; fi
  wait "$pmon_pid" 2>/dev/null || true
  printf 'started=%s\nfinished=%s\nelapsed_wall_seconds=%s\nexit_status=%s\n' "$started_iso" "$(date -Is)" "$(( $(date +%s) - started ))" "$status" > "$profile.time.txt"
  [ "$status" -eq 0 ] || { echo "$(date -Is) failed arm=$arm exit=$status." >> "$ARM_ROOT/evaluation_sequence.log"; exit "$status"; }
  echo "$(date -Is) completed FID-50K arm=$arm." >> "$ARM_ROOT/evaluation_sequence.log"
done

"$PYTHON" - "$COMMON" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
results = {name: json.loads((root / "arms" / name / "evaluation" / "fid_50k.json").read_text()) for name in ("equal", "merge_aware")}
base = results["equal"]["fid_50k"]
out = {
    "status": "completed",
    "training_seed": 20261032,
    "interpretation": "single independent training-seed confirmation; FID sample uncertainty does not include training-seed uncertainty",
    "fid_50k_by_arm": {name: value["fid_50k"] for name, value in results.items()},
    "merge_aware_minus_equal_fid": results["merge_aware"]["fid_50k"] - base,
    "updates_per_branch": {name: value["updates_per_branch"] for name, value in results.items()},
    "sample_seed": results["equal"]["sample_seed"],
    "merge_weights": results["equal"]["merge_weights"],
    "source_results": {name: str((root / "arms" / name / "evaluation" / "fid_50k.json").resolve()) for name in results},
}
path = root / "arms" / "allocation_comparison.json"
path.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY
echo "$(date -Is) both seed-$SEED FID-50K evaluations completed." >> "$ARM_ROOT/evaluation_sequence.log"
