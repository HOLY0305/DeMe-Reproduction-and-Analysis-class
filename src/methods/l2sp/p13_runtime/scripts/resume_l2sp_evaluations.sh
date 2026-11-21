#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
P13="$ROOT/deliverables/DEME_L2SP_TRAINING_P13_20261111"
RUN="$P13/runs"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"

printf 'RESUME_SCALE_0P5_P50 utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$RUN/evaluation_sequence.log"
"$PYTHON" -u "$P13/scripts/evaluate_l2sp_50k.py" --merge scale_0p5 --protocol P50 2>&1 | tee -a "$RUN/evaluate_scale_0p5_p50.log"

printf 'P100_CORRECTED_EQUAL_STARTED utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$RUN/evaluation_sequence.log"
"$PYTHON" -u "$P13/scripts/evaluate_l2sp_50k.py" --merge equal --protocol P100_corrected 2>&1 | tee -a "$RUN/evaluate_equal_p100_corrected.log"

printf 'EVALUATIONS_COMPLETE utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$RUN/evaluation_sequence.log"
