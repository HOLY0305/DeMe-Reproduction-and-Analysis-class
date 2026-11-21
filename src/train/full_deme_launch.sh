#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
EXPERIMENT_DIR="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
ALIGNMENT_DIR="$ROOT/deliverables/DEME_REPRO_ALIGNMENT_20261028"
FIXED_SOURCE="$ROOT/deliverables/P06_20261020_01/source/patched"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$SCRIPT_DIR/train_unconditional_deme_full.py"
EVALUATOR="$EXPERIMENT_DIR/runs/formal_baseline_20261022/evaluate_and_merge.py"
DATA_DIR="$EXPERIMENT_DIR/assets/cifar10/cifar10_imagefolder_train"
MODEL_DIR="$EXPERIMENT_DIR/assets/model/google-ddpm-cifar10-32-267b167"
OLD_REFERENCE="$EXPERIMENT_DIR/runs/formal_baseline_20261022/evaluation/reference"
RUN_ROOT="$ALIGNMENT_DIR/runs/formal_full_finetune_20261028"
GPU_UUID="GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
MIN_FREE_MIB=4000
TRAIN_SEED=20261028

for required in \
  "$PYTHON" \
  "$TRAINER" \
  "$EVALUATOR" \
  "$FIXED_SOURCE/merge.py" \
  "$FIXED_SOURCE/task_vectors.py" \
  "$DATA_DIR/metadata.jsonl" \
  "$DATA_DIR/dataset_manifest.json" \
  "$MODEL_DIR/model_index.json" \
  "$MODEL_DIR/config.json" \
  "$OLD_REFERENCE/cifar10_train_pytorch_fid_v030.npz" \
  "$OLD_REFERENCE/cifar10_train_pytorch_fid_v030.json"; do
  if [[ ! -e "$required" ]]; then
    echo "Required existing asset is missing: $required" >&2
    exit 2
  fi
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$RUN_ROOT"
source_hash_tmp="$RUN_ROOT/source_sha256.current.txt"
sha256sum \
  "$TRAINER" \
  "$FIXED_SOURCE/train_unconditional_deme.py" \
  "$FIXED_SOURCE/merge.py" \
  "$FIXED_SOURCE/task_vectors.py" \
  "$EVALUATOR" \
  "$DATA_DIR/dataset_manifest.json" \
  "$EXPERIMENT_DIR/assets/model/model_manifest.json" \
  "$OLD_REFERENCE/cifar10_train_pytorch_fid_v030.npz" \
  "$OLD_REFERENCE/cifar10_train_pytorch_fid_v030.json" \
  > "$source_hash_tmp"
if [[ -s "$RUN_ROOT/source_sha256.txt" ]]; then
  if ! cmp -s "$source_hash_tmp" "$RUN_ROOT/source_sha256.txt"; then
    rm -f "$source_hash_tmp"
    echo "Source, model, data, or reference hashes changed; refusing to mix with this run root." >&2
    exit 2
  fi
  rm -f "$source_hash_tmp"
else
  mv "$source_hash_tmp" "$RUN_ROOT/source_sha256.txt"
fi

config_tmp="$RUN_ROOT/run_config.current.txt"
cat > "$config_tmp" <<EOF
gpu_uuid=$GPU_UUID
model_dir=$MODEL_DIR
data_dir=$DATA_DIR
seed=$TRAIN_SEED
data_order=PyTorch shuffled DataLoader with explicit generator seed=$TRAIN_SEED, workers=0; each branch starts from the same seed and checkpoint resume restores sampler state
branches=0:[0,250),1:[250,500),2:[500,750),3:[750,1000)
updates_per_branch=20000
effective_batch=64
micro_batch=16
gradient_accumulation_steps=4
learning_rate=0.0002
lr_scheduler=cosine
lr_warmup_steps=500
kd_global_ratio=0.4
prediction_type=epsilon
ddpm_num_steps=1000
ddpm_beta_schedule=linear
full_unet_finetune=true
channel_wise_projection=true
consistency_loss=true
ema=true
checkpointing_steps=1000
checkpoints_total_limit=2
precision=fp32
EOF
if [[ -s "$RUN_ROOT/run_config.txt" ]]; then
  if ! cmp -s "$config_tmp" "$RUN_ROOT/run_config.txt"; then
    rm -f "$config_tmp"
    echo "Training configuration changed; refusing to mix with this run root." >&2
    exit 2
  fi
  rm -f "$config_tmp"
else
  mv "$config_tmp" "$RUN_ROOT/run_config.txt"
fi

check_gpu_memory() {
  local free_mib
  while true; do
    free_mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
    if [[ ! "$free_mib" =~ ^[0-9]+$ ]]; then
      echo "Could not read free memory for the authorized GPU $GPU_UUID" >&2
      return 2
    fi
    if (( free_mib >= MIN_FREE_MIB )); then
      echo "Authorized GPU memory is ready: free=$free_mib MiB, required=$MIN_FREE_MIB MiB"
      return 0
    fi
    echo "Waiting for shared GPU memory: free=$free_mib MiB, required=$MIN_FREE_MIB MiB. No process was stopped."
    sleep 60
  done
}

echo "Authorized device:"
nvidia-smi -i "$GPU_UUID" --query-gpu=uuid,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv

for branch in 0 1 2 3; do
  low=$((branch * 250))
  high=$(((branch + 1) * 250))
  branch_dir="$RUN_ROOT/branch_$(printf '%02d' "$branch")"
  output_dir="$branch_dir/output"
  log_file="$branch_dir/train.log"
  status_file="$branch_dir/status.txt"
  final_checkpoint="$output_dir/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
  mkdir -p "$branch_dir" "$output_dir"

  if [[ -s "$status_file" ]] && grep -q '^COMPLETE updates=20000 ' "$status_file"; then
    if [[ ! -s "$final_checkpoint" ]]; then
      echo "Branch $branch is marked complete but its final EMA checkpoint is missing: $final_checkpoint" >&2
      exit 2
    fi
    echo "Branch $branch already completed; retaining $final_checkpoint"
    continue
  fi

  if [[ -s "$final_checkpoint" ]]; then
    checkpoint_hash=$(sha256sum "$final_checkpoint" | awk '{print $1}')
    printf 'COMPLETE updates=20000 recovered_final_checkpoint=1 seed=%s checkpoint_sha256=%s\n' "$TRAIN_SEED" "$checkpoint_hash" > "$status_file"
    echo "Branch $branch has its final checkpoint; recorded completion without retraining."
    continue
  fi

  check_gpu_memory
  echo "Starting full-finetune branch $branch, timestep range [$low,$high), on $GPU_UUID"
  nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$branch_dir/gpu_before.csv"

  train_args=(
    --train_data_dir "$DATA_DIR"
    --model_config_name_or_path "$MODEL_DIR"
    --resolution 32
    --num_iters 20000
    --train_batch_size 16
    --gradient_accumulation_steps 4
    --learning_rate 0.0002
    --lr_scheduler cosine
    --lr_warmup_steps 500
    --seed "$TRAIN_SEED"
    --ddpm_num_steps 1000
    --ddpm_beta_schedule linear
    --prediction_type epsilon
    --kd_low "$low"
    --kd_high "$high"
    --kd_global_ratio 0.4
    --checkpointing_steps 1000
    --checkpoints_total_limit 2
    --smoke_test
    --use_ema
    --add_lora_layer
    --full_unet_finetune
    --logger none
    --dataloader_num_workers 0
    --output_dir "$output_dir"
  )

  if find "$output_dir" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print -quit | grep -q .; then
    train_args+=(--resume_from_checkpoint latest)
    echo "Resuming branch $branch from its latest complete checkpoint."
  fi

  {
    printf 'GPU_UUID=%s\nBRANCH=%s\nTIMESTEP_RANGE=[%s,%s)\nSEED=%s\nEFFECTIVE_BATCH_SIZE=64\n' "$GPU_UUID" "$branch" "$low" "$high" "$TRAIN_SEED"
    printf '%q ' "$PYTHON" "$TRAINER" "${train_args[@]}"
    printf '\n'
  } > "$branch_dir/command.txt"

  start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf 'RUNNING started_utc=%s branch=%s range=[%s,%s) seed=%s\n' "$start_utc" "$branch" "$low" "$high" "$TRAIN_SEED" > "$status_file"
  set +e
  /usr/bin/time -p "$PYTHON" "$TRAINER" "${train_args[@]}" 2>&1 | tee -a "$log_file"
  pipeline_status=("${PIPESTATUS[@]}")
  set -e
  train_rc=${pipeline_status[0]:-1}
  tee_rc=${pipeline_status[1]:-1}
  if (( train_rc != 0 || tee_rc != 0 )); then
    rc=$train_rc
    if (( rc == 0 )); then rc=$tee_rc; fi
    printf 'FAILED exit_code=%s started_utc=%s failed_utc=%s\n' "$rc" "$start_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status_file"
    exit "$rc"
  fi
  nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$branch_dir/gpu_after.csv"

  if [[ ! -s "$final_checkpoint" ]]; then
    echo "Training exited successfully but final EMA checkpoint is missing: $final_checkpoint" >&2
    printf 'FAILED reason=missing_final_checkpoint started_utc=%s failed_utc=%s\n' "$start_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status_file"
    exit 1
  fi
  checkpoint_hash=$(sha256sum "$final_checkpoint" | awk '{print $1}')
  printf 'COMPLETE updates=20000 started_utc=%s finished_utc=%s seed=%s checkpoint_sha256=%s\n' \
    "$start_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TRAIN_SEED" "$checkpoint_hash" > "$status_file"
done

for branch in 0 1 2 3; do
  status_file="$RUN_ROOT/branch_$(printf '%02d' "$branch")/status.txt"
  checkpoint="$RUN_ROOT/branch_$(printf '%02d' "$branch")/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
  if ! grep -q '^COMPLETE updates=20000 ' "$status_file" || [[ ! -s "$checkpoint" ]]; then
    echo "Branch $branch is not ready for merge/evaluation." >&2
    exit 2
  fi
done

check_gpu_memory
reference_dir="$RUN_ROOT/evaluation/reference"
mkdir -p "$reference_dir"
for name in cifar10_train_pytorch_fid_v030.npz cifar10_train_pytorch_fid_v030.json; do
  source_file="$OLD_REFERENCE/$name"
  target_file="$reference_dir/$name"
  if [[ -e "$target_file" ]]; then
    if ! cmp -s "$source_file" "$target_file"; then
      echo "Existing reference artifact differs; refusing to overwrite: $target_file" >&2
      exit 2
    fi
  else
    ln -s "$source_file" "$target_file"
  fi
done

mkdir -p "$RUN_ROOT/evaluation"
export DEME_RUN_ROOT="$RUN_ROOT"
nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$RUN_ROOT/evaluation/gpu_before.csv"
"$PYTHON" "$EVALUATOR" 2>&1 | tee -a "$RUN_ROOT/evaluation/evaluation.log"
nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$RUN_ROOT/evaluation/gpu_after.csv"
