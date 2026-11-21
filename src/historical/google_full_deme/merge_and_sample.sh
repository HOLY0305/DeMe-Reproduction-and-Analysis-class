#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 2 || ! "$1" =~ ^GPU-[[:xdigit:]-]{36}$ || ( "$2" != "1" && "$2" != "2" ) ]]; then
  echo "Usage: $0 FULL-AUTHORIZED-GPU-UUID ATTEMPT(1|2)" >&2
  exit 2
fi
GPU_UUID=$1
ATTEMPT=$2
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
FIXED_SOURCE="$ROOT/deliverables/P06_20261020_01/source/patched"
EXPERIMENT_DIR="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
RUN_DIR="$EXPERIMENT_DIR/runs/deme_merge_short_attempt_0$ATTEMPT"
LOG_PATH="$EXPERIMENT_DIR/runs/deme_merge_short_attempt_0$ATTEMPT.log"
STATUS_FILE="$RUN_DIR/status.txt"

if [[ ! -x "$PYTHON" ]]; then
  echo "Pinned DeMe Python environment not found: $PYTHON" >&2
  exit 2
fi
if ! nvidia-smi --query-gpu=uuid --format=csv,noheader | tr -d '\r' | grep -Fxq -- "$GPU_UUID"; then
  echo "The supplied UUID is not present in the current nvidia-smi inventory: $GPU_UUID" >&2
  exit 2
fi
if [[ -e "$RUN_DIR" || -e "$LOG_PATH" ]]; then
  echo "Refusing to overwrite existing merge/check attempt: $RUN_DIR" >&2
  exit 2
fi
if [[ "$ATTEMPT" == "2" ]]; then
  PREVIOUS_STATUS="$EXPERIMENT_DIR/runs/deme_merge_short_attempt_01/status.txt"
  if [[ ! -f "$PREVIOUS_STATUS" ]] || ! grep -q '^FAILED ' "$PREVIOUS_STATUS"; then
    echo "Attempt 2 is allowed only after attempt 1 has a recorded failure." >&2
    exit 2
  fi
fi
mkdir -p "$RUN_DIR"
started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
finish() {
  rc=$?
  trap - EXIT
  if [[ $rc -eq 0 ]]; then
    printf 'COMPLETE exit_code=0 finished_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STATUS_FILE"
  else
    printf 'FAILED exit_code=%s started_utc=%s failed_utc=%s\n' "$rc" "$started_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STATUS_FILE"
  fi
  exit "$rc"
}
trap finish EXIT
nvidia-smi -i "$GPU_UUID" --query-gpu=uuid,name,memory.total,memory.used --format=csv
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
timeout 1200s "$PYTHON" "$SCRIPT_DIR/merge_and_sample.py" \
  --output-dir "$RUN_DIR/output" > "$LOG_PATH" 2>&1
cat "$LOG_PATH"
