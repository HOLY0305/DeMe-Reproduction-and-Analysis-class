#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
FINAL="$ROOT/deliverables/DEME_P20_FINAL_ACCEPTANCE_20261121"
PYTHON="$ROOT/P06_20261020_01/env/bin/python3.9"
P20_SCRIPTS="$ROOT/deliverables/DEME_EMA_MERGE_SCALE_P20_20261119/scripts"
PATCHED="$ROOT/deliverables/P06_20261020_01/source/patched"
mkdir -p "$FINAL/logs" /dev/shm/p20_tmp
exec >>"$FINAL/logs/s025_fid_recovery.log" 2>&1
cd "$ROOT"
export TMPDIR=/dev/shm/p20_tmp
export P20_GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
export PYTHONPATH="$FINAL/scripts:$P20_SCRIPTS:$PATCHED${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export TMUX_TMPDIR=/raid/huanghonglin/.tmuxp20

printf '%s P20 s=0.25 FID technical recovery started; no image generation\n' "$(date -Is)"
"$PYTHON" -u "$FINAL/scripts/run_s025_fid_recovery.py"
"$PYTHON" -u "$FINAL/scripts/finalize_p20_recovery.py"
printf '%s P20 technical recovery and final acceptance package complete; stop\n' "$(date -Is)"
