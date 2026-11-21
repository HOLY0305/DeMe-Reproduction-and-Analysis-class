#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
P13="$ROOT/deliverables/DEME_L2SP_TRAINING_P13_20261111"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
RUN="$P13/runs"
FORMAL="$RUN/formal_l2sp_baseline"
LOG="$RUN/evaluation_sequence.log"

for index in 0 1 2 3; do
  branch=$(printf 'branch_%02d' "$index")
  grep -q '^COMPLETE updates=20000 ' "$FORMAL/$branch/status.txt" || {
    echo "Cannot merge/evaluate before all experts complete: $branch" >&2
    exit 2
  }
done

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-a413347d-e341-ea31-7b08-2edac0221c5b

printf 'MERGE_STARTED utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
"$PYTHON" -u "$P13/scripts/merge_l2sp_experts.py" 2>&1 | tee "$RUN/merge.log"

printf 'P50_EQUAL_STARTED utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
"$PYTHON" -u "$P13/scripts/evaluate_l2sp_50k.py" --merge equal --protocol P50 2>&1 | tee "$RUN/evaluate_equal_p50.log"

printf 'P50_SCALE_0P5_STARTED utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
"$PYTHON" -u "$P13/scripts/evaluate_l2sp_50k.py" --merge scale_0p5 --protocol P50 2>&1 | tee "$RUN/evaluate_scale_0p5_p50.log"

printf 'P100_CORRECTED_EQUAL_STARTED utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
"$PYTHON" -u "$P13/scripts/evaluate_l2sp_50k.py" --merge equal --protocol P100_corrected 2>&1 | tee "$RUN/evaluate_equal_p100_corrected.log"

printf 'EVALUATIONS_COMPLETE utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
