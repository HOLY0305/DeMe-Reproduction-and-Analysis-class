#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
P10="$ROOT/deliverables/DEME_BASE_SENSITIVITY_20261108"
P15="$ROOT/deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
RUN_ROOT="$P15/runs/minsnr5_full_finetune"
BASE="$P10/assets/ema_converted_base"
EXPERIMENT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
DATA="$EXPERIMENT/assets/cifar10/cifar10_imagefolder_train"
REFERENCE="$EXPERIMENT/runs/formal_baseline_20261022/evaluation/reference"
FIXED="$ROOT/deliverables/P06_20261020_01/source/patched"
TRAINER="$P15/scripts/train_minsnr_deme.py"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
MIN_FREE_MIB=4000
SEED=20261028

for required in \
  "$PYTHON" "$TRAINER" "$BASE/p10_base_manifest.json" \
  "$BASE/diffusion_pytorch_model.bin" "$DATA/metadata.jsonl" \
  "$DATA/dataset_manifest.json" "$REFERENCE/cifar10_train_pytorch_fid_v030.npz" \
  "$FIXED/train_unconditional_deme.py" "$FIXED/merge.py" "$FIXED/task_vectors.py"; do
  [[ -s "$required" ]] || { echo "Missing required P10 asset: $required" >&2; exit 2; }
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$RUN_ROOT"
hash_tmp="$RUN_ROOT/source_sha256.current.txt"
sha256sum \
  "$TRAINER" "$FIXED/train_unconditional_deme.py" "$FIXED/merge.py" "$FIXED/task_vectors.py" \
  "$P10/scripts/prepare_ema_base.py" "$BASE/p10_base_manifest.json" "$BASE/diffusion_pytorch_model.bin" \
  "$EXPERIMENT/assets/model/model_manifest.json" "$DATA/dataset_manifest.json" \
  "$REFERENCE/cifar10_train_pytorch_fid_v030.npz" > "$hash_tmp"
if [[ -s "$RUN_ROOT/source_sha256.txt" ]]; then
  if ! cmp -s "$hash_tmp" "$RUN_ROOT/source_sha256.txt"; then
    rm -f "$hash_tmp"
    echo "P10 source/base/data/reference hashes changed; refusing to mix this run." >&2
    exit 2
  fi
  rm -f "$hash_tmp"
else
  mv "$hash_tmp" "$RUN_ROOT/source_sha256.txt"
fi

config_tmp="$RUN_ROOT/run_config.current.txt"
cat > "$config_tmp" <<EOF
base=VainF Diff-Pruning v0.0.1 EMA; source SHA256=6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3
mapped_base_snapshot=$BASE
gpu_uuid=$GPU_UUID
seed=$SEED; each branch independently starts at this seed; workers=0; shuffled DataLoader generator explicit
method=Min-SNR-5-DeMe; gamma=5; epsilon per-example MSE weight=min(SNR,5)/SNR; consistency loss unweighted
branches=0:[0,250),1:[250,500),2:[500,750),3:[750,1000)
updates_per_branch=20000
effective_batch=64; micro_batch=16; gradient_accumulation_steps=4
optimizer=AdamW betas=(0.95,0.999), weight_decay=1e-6, eps=1e-8
learning_rate=0.0002; lr_scheduler=cosine; lr_warmup_steps=500
kd_global_ratio=0.4; prediction_type=epsilon; ddpm_num_steps=1000; ddpm_beta_schedule=linear
full_unet_finetune=true; channel_wise_projection=true; consistency_loss=true; ema=true
checkpointing_steps=1000; checkpoints_total_limit=2; precision=fp32
EOF
if [[ -s "$RUN_ROOT/run_config.txt" ]]; then
  if ! cmp -s "$config_tmp" "$RUN_ROOT/run_config.txt"; then
    rm -f "$config_tmp"
    echo "P10 training configuration changed; refusing to mix this run." >&2
    exit 2
  fi
  rm -f "$config_tmp"
else
  mv "$config_tmp" "$RUN_ROOT/run_config.txt"
fi

gpu_status() {
  nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv
}
check_gpu_memory() {
  while true; do
    free_mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
    [[ "$free_mib" =~ ^[0-9]+$ ]] || { echo "Cannot read authorized GPU memory." >&2; return 2; }
    if (( free_mib >= MIN_FREE_MIB )); then
      echo "Authorized GPU ready: free=${free_mib}MiB, required=${MIN_FREE_MIB}MiB"
      return 0
    fi
    echo "Waiting for shared GPU memory: free=${free_mib}MiB, required=${MIN_FREE_MIB}MiB; no other process will be stopped."
    sleep 60
  done
}

gpu_status
for branch in 0 1 2 3; do
  low=$((branch * 250)); high=$(((branch + 1) * 250))
  branch_dir="$RUN_ROOT/branch_$(printf '%02d' "$branch")"
  output_dir="$branch_dir/output"
  log_file="$branch_dir/train.log"
  status_file="$branch_dir/status.txt"
  final_checkpoint="$output_dir/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
  mkdir -p "$output_dir"

  if [[ -s "$status_file" ]] && grep -q '^COMPLETE updates=20000 ' "$status_file"; then
    [[ -s "$final_checkpoint" ]] || { echo "Completed branch is missing final EMA checkpoint: $final_checkpoint" >&2; exit 2; }
    echo "Branch $branch already complete; retaining its checkpoint."
    continue
  fi

  check_gpu_memory
  echo "Starting EMA-base Min-SNR-5 full DeMe branch $branch, range [$low,$high), seed $SEED."
  gpu_status > "$branch_dir/gpu_before.csv"
  args=(
    --train_data_dir "$DATA"
    --model_config_name_or_path "$BASE"
    --resolution 32 --num_iters 20000
    --train_batch_size 16 --gradient_accumulation_steps 4
    --learning_rate 0.0002 --lr_scheduler cosine --lr_warmup_steps 500 --min_snr_gamma 5
    --seed "$SEED" --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon
    --kd_low "$low" --kd_high "$high" --kd_global_ratio 0.4
    --checkpointing_steps 1000 --checkpoints_total_limit 2 --smoke_test
    --use_ema --add_lora_layer --full_unet_finetune --logger none
    --dataloader_num_workers 0 --output_dir "$output_dir"
  )
  if find "$output_dir" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print -quit | grep -q .; then
    args+=(--resume_from_checkpoint latest)
    echo "Resuming branch $branch from the latest complete Accelerate checkpoint."
  fi

  {
    printf 'GPU_UUID=%s\nBRANCH=%s\nTIMESTEP_RANGE=[%s,%s)\nSEED=%s\nEFFECTIVE_BATCH_SIZE=64\nBASE_SHA256=%s\n' \
      "$GPU_UUID" "$branch" "$low" "$high" "$SEED" \
      "$(awk '/translated_checkpoint_sha256/{gsub(/[",]/,"",$2); print $2}' "$BASE/p10_base_manifest.json")"
    printf '%q ' "$PYTHON" "$TRAINER" "${args[@]}"
    printf '\n'
  } > "$branch_dir/command.txt"
  start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf 'RUNNING started_utc=%s branch=%s range=[%s,%s) seed=%s\n' "$start_utc" "$branch" "$low" "$high" "$SEED" > "$status_file"

  set +e
  /usr/bin/time -p "$PYTHON" "$TRAINER" "${args[@]}" 2>&1 | tee -a "$log_file"
  statuses=("${PIPESTATUS[@]}")
  set -e
  train_rc=${statuses[0]:-1}; tee_rc=${statuses[1]:-1}
  if (( train_rc != 0 || tee_rc != 0 )); then
    rc=$train_rc; (( rc == 0 )) && rc=$tee_rc
    printf 'FAILED exit_code=%s started_utc=%s failed_utc=%s\n' "$rc" "$start_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status_file"
    exit "$rc"
  fi
  gpu_status > "$branch_dir/gpu_after.csv"
  [[ -s "$final_checkpoint" ]] || { echo "Training exited without final EMA checkpoint: $final_checkpoint" >&2; exit 1; }
  checkpoint_hash=$(sha256sum "$final_checkpoint" | awk '{print $1}')
  printf 'COMPLETE updates=20000 started_utc=%s finished_utc=%s seed=%s checkpoint_sha256=%s\n' \
    "$start_utc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SEED" "$checkpoint_hash" > "$status_file"
done

for branch in 0 1 2 3; do
  status_file="$RUN_ROOT/branch_$(printf '%02d' "$branch")/status.txt"
  checkpoint="$RUN_ROOT/branch_$(printf '%02d' "$branch")/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
  if ! grep -q '^COMPLETE updates=20000 ' "$status_file" || [[ ! -s "$checkpoint" ]]; then
    echo "Branch $branch is not ready for P10 merge/evaluation." >&2
    exit 2
  fi
done
echo "All four EMA-base Min-SNR-5 branches completed 20,000 updates. Evaluation is a separate P15 step."
