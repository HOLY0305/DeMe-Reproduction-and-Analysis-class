#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
P12="$ROOT/deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110"
P10="$ROOT/deliverables/DEME_BASE_SENSITIVITY_20261108"
P11="$ROOT/deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
EXPERIMENT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
FIXED="$ROOT/deliverables/P06_20261020_01/source/patched"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$P12/scripts/train_pooled_deme.py"
CONTRACTS="$FIXED/deme_contracts.py"
BASE="$P10/assets/ema_converted_base"
DATA="$EXPERIMENT/assets/cifar10/cifar10_imagefolder_train"
DATA_MANIFEST="$DATA/dataset_manifest.json"
REFERENCE="$EXPERIMENT/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
REFERENCE_JSON="${REFERENCE%.npz}.json"
RUN="$P12/runs/pooled80k"
OUT="$RUN/output"
LOG="$RUN/train.log"
STATUS="$RUN/status.txt"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
TRAIN_SEED=20261110
MIN_FREE_MIB=4000
FINAL_CHECKPOINT="$OUT/checkpoint-80000/unet_ema_lora/diffusion_pytorch_model.bin"

for required in "$PYTHON" "$TRAINER" "$CONTRACTS" "$BASE/config.json" \
  "$BASE/diffusion_pytorch_model.bin" "$BASE/scheduler_config.json" \
  "$DATA/metadata.jsonl" "$DATA_MANIFEST" "$REFERENCE" "$REFERENCE_JSON"; do
  [[ -s "$required" ]] || { echo "Required P10 asset is missing: $required" >&2; exit 2; }
done

mkdir -p "$RUN" "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED${PYTHONPATH:+:$PYTHONPATH}"

if [[ -s "$STATUS" ]] && grep -q '^COMPLETE updates=80000 ' "$STATUS"; then
  [[ -s "$FINAL_CHECKPOINT" ]] || { echo "Completed marker lacks final EMA checkpoint" >&2; exit 2; }
  echo "Pooled 80K already completed; no retraining."
  exit 0
fi

hash_file="$RUN/source_sha256.txt"
hash_tmp="$RUN/source_sha256.current.txt"
sha256sum "$TRAINER" "$CONTRACTS" \
  "$P10/assets/ema_converted_base/p10_base_manifest.json" \
  "$BASE/diffusion_pytorch_model.bin" "$BASE/config.json" "$BASE/scheduler_config.json" \
  "$DATA_MANIFEST" "$REFERENCE" "$REFERENCE_JSON" \
  "$P11/scripts/run_p11_sampling.py" > "$hash_tmp"
if [[ -s "$hash_file" ]]; then
  cmp -s "$hash_tmp" "$hash_file" || { rm -f "$hash_tmp"; echo "Code/data/base/reference hashes changed; refusing to mix this run." >&2; exit 2; }
  rm -f "$hash_tmp"
else
  mv "$hash_tmp" "$hash_file"
fi

config_file="$RUN/run_config.txt"
config_tmp="$RUN/run_config.current.txt"
cat > "$config_tmp" <<EOF
experiment=Pooled DeMe-objective Fine-tuning
gpu_uuid=$GPU_UUID
base=VainF EMA P10 converted snapshot; sha256=$(sha256sum "$BASE/diffusion_pytorch_model.bin" | awk '{print $1}')
student_count=1
student=full CIFAR U-Net + 9 identity-initialized channel-wise projections; all trainable
teacher=same P10 EMA base; frozen
trainable_parameter_count=36237827
updates=80000 continuous optimizer updates
effective_batch=64; microbatch=16; gradient_accumulation=4
optimizer=AdamW betas=(0.95,0.999), weight_decay=1e-6, eps=1e-8
learning_rate=0.0002; scheduler=cosine; warmup=500 over 80000 updates
precision=FP32
loss=noise-prediction MSE + same teacher consistency MSE, coefficient 1
timestep=each microbatch selects one of four 250-step bins uniformly; then p=0.4 global [0,1000), else symmetric local sampling in selected bin
global_local_sampling_unit=microbatch; pooled marginal per-timestep distribution is uniform in expectation; microbatch correlation differs from per-example uniform sampling
projection=9 layers, 491520 projection parameters, identity initialized
ema=enabled; evaluate final update-80000 EMA state dict
checkpointing_steps=1000; checkpoints_total_limit=2; resume=Accelerate latest full-state checkpoint
seed=$TRAIN_SEED; workers=0
data=$DATA
reference=$REFERENCE
EOF
if [[ -s "$config_file" ]]; then
  cmp -s "$config_tmp" "$config_file" || { rm -f "$config_tmp"; echo "Training config changed; refusing to mix this run." >&2; exit 2; }
  rm -f "$config_tmp"
else mv "$config_tmp" "$config_file"; fi

if [[ -s "$FINAL_CHECKPOINT" ]]; then
  echo "Final EMA checkpoint exists without completion marker; recording completion without training."
  checkpoint_hash=$(sha256sum "$FINAL_CHECKPOINT" | awk '{print $1}')
  printf 'COMPLETE updates=80000 recovered_final_checkpoint=1 seed=%s checkpoint_sha256=%s\n' "$TRAIN_SEED" "$checkpoint_hash" > "$STATUS"
  exit 0
fi

if find "$OUT" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print -quit | grep -q .; then
  RESUME_ARGS=(--resume_from_checkpoint latest)
else
  RESUME_ARGS=()
fi

while true; do
  free_mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
  [[ "$free_mib" =~ ^[0-9]+$ ]] || { echo "Could not read free GPU memory" >&2; exit 2; }
  if (( free_mib >= MIN_FREE_MIB )); then
    echo "Authorized GPU ready: free=$free_mib MiB; requirement=$MIN_FREE_MIB MiB"
    break
  fi
  echo "Waiting for shared GPU memory: free=$free_mib MiB; no other process will be stopped."
  sleep 60
done

nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$RUN/gpu_before.csv"
ARGS=(
  --train_data_dir "$DATA"
  --model_config_name_or_path "$BASE"
  --resolution 32
  --num_iters 80000
  --train_batch_size 16
  --gradient_accumulation_steps 4
  --learning_rate 0.0002
  --lr_scheduler cosine
  --lr_warmup_steps 500
  --adam_beta1 0.95 --adam_beta2 0.999 --adam_weight_decay 1e-6 --adam_epsilon 1e-8
  --seed "$TRAIN_SEED"
  --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon
  --kd_low 0 --kd_high 1000 --kd_global_ratio 0.4 --pooled_timestep_sampling
  --checkpointing_steps 1000 --checkpoints_total_limit 2
  --smoke_test --use_ema --add_lora_layer --full_unet_finetune
  --mixed_precision no --logger none --dataloader_num_workers 0
  --output_dir "$OUT"
  "${RESUME_ARGS[@]}"
)
{
  printf 'GPU_UUID=%s\nTRAIN_SEED=%s\n' "$GPU_UUID" "$TRAIN_SEED"
  printf '%q ' "$PYTHON" "$TRAINER" "${ARGS[@]}"
  printf '\n'
} > "$RUN/command.txt"

started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'RUNNING started_utc=%s target_updates=80000 seed=%s\n' "$started_utc" "$TRAIN_SEED" > "$STATUS"
set +e
/usr/bin/time -p "$PYTHON" -u "$TRAINER" "${ARGS[@]}" 2>&1 | tee -a "$LOG"
pipeline_status=("${PIPESTATUS[@]}")
set -e
train_rc=${pipeline_status[0]:-1}
tee_rc=${pipeline_status[1]:-1}
if (( train_rc != 0 || tee_rc != 0 )); then
  rc=$train_rc; (( rc != 0 )) || rc=$tee_rc
  printf 'FAILED exit_code=%s started_utc=%s failed_utc=%s\n' "$rc" "$started_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STATUS"
  exit "$rc"
fi
nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$RUN/gpu_after.csv"
[[ -s "$FINAL_CHECKPOINT" ]] || { echo "Trainer returned success but update-80000 EMA weights are missing." >&2; exit 1; }
checkpoint_hash=$(sha256sum "$FINAL_CHECKPOINT" | awk '{print $1}')
printf 'COMPLETE updates=80000 started_utc=%s finished_utc=%s seed=%s checkpoint_sha256=%s\n' \
  "$started_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TRAIN_SEED" "$checkpoint_hash" > "$STATUS"
echo "Pooled 80K complete: $FINAL_CHECKPOINT ($checkpoint_hash)"
