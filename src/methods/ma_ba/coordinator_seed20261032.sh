#!/usr/bin/env bash
set -euo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
BASE="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
EXP="$BASE/runs/ma_ba_online_allocation_20261024"
RUN="$EXP/common_seed_20261032"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"

while [ ! -s "$RUN/evaluation_profiles/merge_signal.time.txt" ]; do
  if rg -q 'common-prefix failed|reported an error' "$RUN/evaluation_profiles/merge_signal.log" 2>/dev/null; then
    echo "$(date -Is) merge signal failed; coordinator stopping." >> "$RUN/evaluation_profiles/coordinator.log"
    exit 1
  fi
  sleep 30
done
if ! rg -q 'exit_status=0' "$RUN/evaluation_profiles/merge_signal.time.txt"; then
  echo "$(date -Is) merge signal exited unsuccessfully; coordinator stopping." >> "$RUN/evaluation_profiles/coordinator.log"
  exit 1
fi

"$PYTHON" "$EXP/plan_twoarm_seed20261032.py" > "$RUN/evaluation/allocation_plan.log" 2>&1
if ! rg -q '"status": "locked_before_final_fid"' "$RUN/evaluation/allocation.json"; then
  echo "$(date -Is) no stable signal; fresh signal unstable, no FID arms will be run." >> "$RUN/arms/sequence.log"
  echo "$(date -Is) fresh signal unstable; coordinator finished without continuation." >> "$RUN/evaluation_profiles/coordinator.log"
  exit 0
fi

bash "$EXP/continue_two_arms_seed20261032.sh" & continuation_pid=$!
bash "$EXP/evaluate_two_arms_seed20261032.sh" & evaluator_pid=$!
if wait "$continuation_pid"; then continuation_status=0; else continuation_status=$?; fi
if wait "$evaluator_pid"; then evaluator_status=0; else evaluator_status=$?; fi
printf 'finished=%s\ncontinuation_status=%s\nevaluator_status=%s\n' "$(date -Is)" "$continuation_status" "$evaluator_status" > "$RUN/evaluation_profiles/coordinator.status"
test "$continuation_status" -eq 0 -a "$evaluator_status" -eq 0
