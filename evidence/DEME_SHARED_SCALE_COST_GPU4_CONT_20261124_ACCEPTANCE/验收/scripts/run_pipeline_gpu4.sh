#!/usr/bin/env bash
set -euo pipefail
ROOT=/raid/researcher/workspace/Generative
cd "$ROOT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
exec "$ROOT/P06_20261020_01/env/bin/python" -u "$ROOT/deliverables/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124/验收/scripts/run_e3_gpu4.py"
