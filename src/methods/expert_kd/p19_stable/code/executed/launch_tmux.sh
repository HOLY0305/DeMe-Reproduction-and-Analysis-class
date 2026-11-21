#!/usr/bin/env bash
# P19 tmux launcher; requires Luna to implement and inspect run_p19.py first.
set -Eeuo pipefail
P19_OUT="${P19_OUT:-/raid/huanghonglin/workspace/Generative/deliverables/DEME_P19_STABLE_POSTMERGE_KD_AB_20261119}"
SESSION='deme_p19_stable_kd'
PYTHON="${P19_PYTHON:-/raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/python}"

command -v tmux >/dev/null || { echo 'BLOCKED: tmux unavailable' >&2; exit 21; }
[[ -x "$PYTHON" ]] || { echo "BLOCKED: expected Python not executable: $PYTHON" >&2; exit 22; }
[[ -s "$P19_OUT/scripts/run_p19.py" ]] || { echo 'BLOCKED: Luna has not implemented actual run_p19.py' >&2; exit 23; }
[[ -s "$P19_OUT/scripts/pipeline_tmux.sh" ]] || { echo 'BLOCKED: missing pipeline_tmux.sh' >&2; exit 24; }
[[ -s "$P19_OUT/protocol/P19_PREREGISTRATION.json" ]] || { echo 'BLOCKED: missing frozen preregistration' >&2; exit 25; }
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "REFUSED: existing tmux session $SESSION (avoid duplicate training)" >&2
  exit 26
fi
if [[ -f "$P19_OUT/STATUS.json" ]] && grep -q '"status"[[:space:]]*:[[:space:]]*"COMPLETE"' "$P19_OUT/STATUS.json"; then
  echo 'REFUSED: P19 is already COMPLETE; no additional run is authorized' >&2
  exit 28
fi
if [[ -e "$P19_OUT/STATUS.json" ]] && [[ "${P19_APPROVED_RESUME:-}" != 'YES' ]]; then
  echo 'REFUSED: existing P19 STATUS.json; an operator must verify a complete snapshot then set P19_APPROVED_RESUME=YES' >&2
  exit 27
fi
mkdir -p "$P19_OUT/logs"
P19_APPROVED_RESUME_VALUE="${P19_APPROVED_RESUME:-}"
# Only the server's shell/OS runs stages after detaching, not the Chat session.
tmux new-session -d -s "$SESSION" \
  "env PYTHONDONTWRITEBYTECODE=1 P19_OUT=$(printf '%q' "$P19_OUT") P19_PYTHON=$(printf '%q' "$PYTHON") P19_APPROVED_RESUME=$(printf '%q' "$P19_APPROVED_RESUME_VALUE") bash $(printf '%q' "$P19_OUT/scripts/pipeline_tmux.sh")"
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  echo 'WARNING: session may have exited immediately; inspect pipeline.log and STATUS.json' >&2
fi
printf 'tmux session: %s\nOutput: %s\nLog: %s/logs/pipeline.log\n' "$SESSION" "$P19_OUT" "$P19_OUT"
