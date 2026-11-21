#!/usr/bin/env bash
# P19 workflow only. Luna MUST implement run_p19.py's documented subcommands.
set -Eeuo pipefail
umask 027
P19_OUT="${P19_OUT:-/raid/huanghonglin/workspace/Generative/deliverables/DEME_P19_STABLE_POSTMERGE_KD_AB_20261119}"
PYTHON="${P19_PYTHON:-/raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/python}"
DRIVER="$P19_OUT/scripts/run_p19.py"
mkdir -p "$P19_OUT/logs"
exec > >(tee -a "$P19_OUT/logs/pipeline.log") 2>&1

write_shell_status() {
  local stage="$1" state="$2" exit_code="$3"
  "$PYTHON" - "$P19_OUT" "$stage" "$state" "$exit_code" <<'PY'
from pathlib import Path
import json, os, sys, tempfile, datetime
root=Path(sys.argv[1]); stage=sys.argv[2]; state=sys.argv[3]; exit_code=int(sys.argv[4]);
data={'status':state,'last_stage':stage,'shell_exit_code':exit_code,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
# Do not overwrite rich statuses written by run_p19.py unless the pipeline failed.
p=root/'logs'/'pipeline_shell_status.json'
if state != 'COMPLETE':
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=str(root), delete=False) as f:
        json.dump(data,f,ensure_ascii=False,indent=2); f.write('\n'); temp=f.name
    os.replace(temp,p)
PY
}
STAGE='SETUP'
on_exit() {
  local code=$?
  if (( code != 0 )); then
    echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] FAILED stage=$STAGE exit=$code"
    write_shell_status "$STAGE" 'STOPPED_TECHNICAL' "$code" || true
  fi
}
trap on_exit EXIT

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START P19 pipeline pid=$$ session=${TMUX:-none}"
[[ -s "$DRIVER" ]] || { echo "Missing implemented driver: $DRIVER"; exit 30; }
[[ -s "$P19_OUT/protocol/P19_PREREGISTRATION.json" ]] || { echo 'Missing frozen protocol'; exit 31; }

STAGE='preflight'; echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START $STAGE"
"$PYTHON" -u "$DRIVER" preflight
STAGE='train_A'; echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START $STAGE"
"$PYTHON" -u "$DRIVER" train --variant A --resume-auto
STAGE='train_B'; echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START $STAGE"
"$PYTHON" -u "$DRIVER" train --variant B --resume-auto
STAGE='eval_A'; echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START $STAGE"
"$PYTHON" -u "$DRIVER" eval --variant A --resume-auto
STAGE='eval_B'; echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START $STAGE"
"$PYTHON" -u "$DRIVER" eval --variant B --resume-auto
STAGE='finalize'; echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START $STAGE"
"$PYTHON" -u "$DRIVER" finalize
# Finalize MUST have written a COMPLETE status only on successful verified delivery.
"$PYTHON" - "$P19_OUT/STATUS.json" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]); value=json.loads(p.read_text())
assert value.get('status')=='COMPLETE', 'finalize did not publish verified COMPLETE'
PY
echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] COMPLETE P19; STOP; DO NOT START P20"
