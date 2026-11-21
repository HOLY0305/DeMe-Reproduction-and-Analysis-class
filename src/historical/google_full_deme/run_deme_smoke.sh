#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "Usage: $0 GPU-UUID ATTEMPT(1|2)" >&2
  echo "Run from a native shell/SSH session that can access the authorized V100." >&2
}

if [[ $# -ne 2 ]]; then
  usage
  exit 2
fi

GPU_UUID=$1
ATTEMPT=$2
if [[ ! "$GPU_UUID" =~ ^GPU-[[:xdigit:]-]{36}$ ]]; then
  echo "Expected a full NVIDIA GPU UUID in GPU-<36 hexadecimal/hyphen characters> form." >&2
  exit 2
fi
if [[ "$ATTEMPT" != "1" && "$ATTEMPT" != "2" ]]; then
  echo "ATTEMPT must be 1 or 2; the smoke is limited to two attempts." >&2
  exit 2
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
EXPERIMENT_DIR="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
FIXED_SOURCE="$ROOT/deliverables/P06_20261020_01/source/patched"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
DATA_DIR="$EXPERIMENT_DIR/assets/cifar10/cifar10_imagefolder_train"
MODEL_DIR="$EXPERIMENT_DIR/assets/model/google-ddpm-cifar10-32-267b167"
RUN_DIR="$EXPERIMENT_DIR/runs/smoke_attempt_0$ATTEMPT"

if [[ ! -x "$PYTHON" ]]; then
  echo "Pinned DeMe Python environment not found: $PYTHON" >&2
  exit 2
fi
if [[ ! -f "$DATA_DIR/metadata.jsonl" ]]; then
  echo "Prepared CIFAR-10 ImageFolder is missing; run prepare_cifar10_imagefolder.py first." >&2
  exit 2
fi
if [[ ! -f "$MODEL_DIR/model_index.json" || ! -f "$MODEL_DIR/config.json" || ! -f "$MODEL_DIR/scheduler_config.json" ]]; then
  echo "Pinned google/ddpm-cifar10-32 model files are incomplete: $MODEL_DIR" >&2
  exit 2
fi
if [[ ! -f "$FIXED_SOURCE/train_unconditional_deme.py" || ! -f "$FIXED_SOURCE/deme_contracts.py" ]]; then
  echo "Fixed patched DeMe source files are missing: $FIXED_SOURCE" >&2
  exit 2
fi
if [[ ! -f "$DATA_DIR/dataset_manifest.json" ]]; then
  echo "CIFAR-10 validation manifest is missing." >&2
  exit 2
fi
if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to overwrite existing smoke attempt directory: $RUN_DIR" >&2
  exit 2
fi
if [[ "$ATTEMPT" == "2" ]]; then
  PREVIOUS_STATUS="$EXPERIMENT_DIR/runs/smoke_attempt_01/status.txt"
  if [[ ! -f "$PREVIOUS_STATUS" ]] || ! grep -q '^FAILED ' "$PREVIOUS_STATUS"; then
    echo "Attempt 2 is allowed only after attempt 1 has a recorded failure." >&2
    exit 2
  fi
fi

mkdir -p "$RUN_DIR/runtime" "$RUN_DIR/output"
STATUS_FILE="$RUN_DIR/status.txt"
started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
finish() {
  rc=$?
  trap - EXIT
  if [[ $rc -eq 0 ]]; then
    printf 'COMPLETE exit_code=0 finished_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STATUS_FILE"
  else
    printf 'FAILED exit_code=%s started_utc=%s failed_utc=%s\n' "$rc" "$started_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STATUS_FILE"
    echo "Smoke attempt failed; logs and partial outputs are retained at $RUN_DIR" >&2
  fi
  exit "$rc"
}
trap finish EXIT

if ! nvidia-smi --query-gpu=uuid --format=csv,noheader | tr -d '\r' | grep -Fxq -- "$GPU_UUID"; then
  echo "The supplied UUID is not present in the current nvidia-smi inventory: $GPU_UUID" >&2
  exit 2
fi
nvidia-smi -i "$GPU_UUID" --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv \
  | tee "$RUN_DIR/gpu_before.csv"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

cp "$FIXED_SOURCE/train_unconditional_deme.py" "$RUN_DIR/runtime/train_unconditional_deme.py"
"$PYTHON" "$SCRIPT_DIR/prepare_smoke_trainer.py" \
  --source "$FIXED_SOURCE/train_unconditional_deme.py" \
  --output "$RUN_DIR/runtime/train_unconditional_deme.py" \
  > "$RUN_DIR/runtime_overlay_manifest.json"
sha256sum \
  "$FIXED_SOURCE/train_unconditional_deme.py" \
  "$FIXED_SOURCE/merge.py" \
  "$FIXED_SOURCE/task_vectors.py" \
  "$ROOT/deliverables/P06_20261020_01/patches/DeMe_P05.patch" \
  "$ROOT/deliverables/P06_20261020_01/patches/DeMe_P06.patch" \
  > "$RUN_DIR/fixed_source_sha256.txt"

echo "Starting the <=60-second one-device CUDA probe on $GPU_UUID" | tee "$RUN_DIR/cuda_probe.log"
timeout 60s "$PYTHON" "$SCRIPT_DIR/cuda_smoke_check.py" 2>&1 | tee -a "$RUN_DIR/cuda_probe.log"

TRAIN_ARGS=(
  --train_data_dir "$DATA_DIR"
  --model_config_name_or_path "$MODEL_DIR"
  --resolution 32
  --num_iters 5
  --train_batch_size 1
  --gradient_accumulation_steps 1
  --learning_rate 0.0002
  --lr_scheduler constant
  --lr_warmup_steps 0
  --ddpm_num_steps 1000
  --ddpm_beta_schedule linear
  --prediction_type epsilon
  --kd_low 0
  --kd_high 250
  --kd_global_ratio 0.4
  --checkpointing_steps 5
  --checkpoints_total_limit 1
  --smoke_test
  --use_ema
  --add_lora_layer
  --logger none
  --dataloader_num_workers 0
  --output_dir "$RUN_DIR/output"
)
{
  printf 'GPU_UUID=%s\nATTEMPT=%s\n' "$GPU_UUID" "$ATTEMPT"
  printf 'CUDA_VISIBLE_DEVICES=%q HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1\n' "$GPU_UUID"
  printf 'PYTHONPATH=%q\n' "$FIXED_SOURCE"
  printf '%q ' /usr/bin/time -v -o "$RUN_DIR/time.txt" timeout 1200s \
    "$PYTHON" "$RUN_DIR/runtime/train_unconditional_deme.py" "${TRAIN_ARGS[@]}"
  printf '\n'
} > "$RUN_DIR/command.txt"

echo "Starting DeMe smoke: branch [0,250), p=0.4, max 5 optimizer updates, timeout 20 minutes." \
  | tee "$RUN_DIR/train.log"
(
  /usr/bin/time -v -o "$RUN_DIR/time.txt" \
    timeout 1200s "$PYTHON" "$RUN_DIR/runtime/train_unconditional_deme.py" "${TRAIN_ARGS[@]}"
) >> "$RUN_DIR/train.log" 2>&1 &
TRAIN_PID=$!
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  nvidia-smi -i "$GPU_UUID" \
    --query-gpu=timestamp,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw \
    --format=csv,noheader,nounits >> "$RUN_DIR/gpu_usage.csv" 2>&1 || true
  sleep 1
done
wait "$TRAIN_PID"
nvidia-smi -i "$GPU_UUID" --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv \
  | tee "$RUN_DIR/gpu_after.csv"

"$PYTHON" "$SCRIPT_DIR/record_smoke_result.py" \
  --run-dir "$RUN_DIR" --gpu-uuid "$GPU_UUID" \
  | tee "$RUN_DIR/result_validation.log"
echo "DeMe smoke complete: $RUN_DIR/smoke_result.json"
