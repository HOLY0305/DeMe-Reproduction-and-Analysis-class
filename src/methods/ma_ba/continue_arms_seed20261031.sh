#!/usr/bin/env bash
set -euo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
BASE="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
EXP="$BASE/runs/ma_ba_online_allocation_20261024"
SEED=20261031
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$BASE/runs/formal_baseline_20261022/runtime/train_unconditional_deme.py"
DATA="$BASE/assets/cifar10/cifar10_imagefolder_train"
MODEL="$BASE/assets/model/google-ddpm-cifar10-32-267b167"
PATCH="$ROOT/deliverables/P06_20261020_01/source/patched"
COMMON="$EXP/common_seed_$SEED"
ARM_ROOT="$COMMON/arms"
ALLOCATION="$COMMON/evaluation/allocation.json"
mkdir -p "$ARM_ROOT"
exec 9>"$ARM_ROOT/sequence.lock"
if ! flock -n 9; then
  printf '%s another arm continuation owns the lock; exiting.\n' "$(date -Is)" >> "$ARM_ROOT/sequence.log"
  exit 0
fi

while [ ! -s "$ALLOCATION" ] || ! rg -q 'all seed-20261031 utility probes completed' "$COMMON/evaluation_profiles/sequence.log" 2>/dev/null; do
  if rg -q 'failed; inspect|reported an error' "$COMMON/evaluation_profiles/sequence.log" 2>/dev/null; then
    printf '%s utility sequence failed; arm continuation is waiting for repair.\n' "$(date -Is)" >> "$ARM_ROOT/sequence.log"
    exit 1
  fi
  sleep 60
done

wait_for_gpu_memory() {
  local free_mib
  while :; do
    free_mib=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free_mib" -ge 4900 ]; then
      printf '%s authorized GPU memory ready: %s MiB free.\n' "$(date -Is)" "$free_mib" >> "$ARM_ROOT/sequence.log"
      return
    fi
    printf '%s waiting for authorized GPU memory: %s MiB free.\n' "$(date -Is)" "$free_mib" >> "$ARM_ROOT/sequence.log"
    sleep 60
  done
}

for arm in equal fixed_skew local_loss merge_aware; do
  for branch in 0 1 2 3; do
    branch_tag=$(printf '%02d' "$branch")
    branch_dir="$ARM_ROOT/$arm/branch_$branch_tag"
    output="$branch_dir/output"
    source_checkpoint="$COMMON/branch_$branch_tag/output/checkpoint-12000"
    target=$("$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["arms"][sys.argv[2]]["final_branch_updates"][int(sys.argv[3])])' "$ALLOCATION" "$arm" "$branch")
    mkdir -p "$branch_dir"
    if [ ! -s "$source_checkpoint/unet_ema_lora/diffusion_pytorch_model.bin" ]; then
      printf '%s missing common checkpoint for %s branch %s.\n' "$(date -Is)" "$arm" "$branch_tag" >> "$ARM_ROOT/sequence.log"
      exit 1
    fi
    if [ -s "$branch_dir/status.txt" ] && rg -q "target_updates=$target$" "$branch_dir/status.txt"; then
      printf '%s already complete: %s branch %s at %s.\n' "$(date -Is)" "$arm" "$branch_tag" "$target" >> "$ARM_ROOT/sequence.log"
      continue
    fi
    if [ -s "$output/checkpoint-$target/unet_ema_lora/diffusion_pytorch_model.bin" ]; then
      printf 'COMPLETE seed=%s arm=%s branch=%s target_updates=%s recovered_from_checkpoint=yes\n' "$SEED" "$arm" "$branch_tag" "$target" > "$branch_dir/status.txt"
      continue
    fi
    mkdir -p "$output"
    if [ ! -s "$output/checkpoint-12000/unet_ema_lora/diffusion_pytorch_model.bin" ]; then
      cp -a "$source_checkpoint" "$output/checkpoint-12000"
    fi
    if [ "$target" -le 12000 ]; then
      printf 'COMPLETE seed=%s arm=%s branch=%s target_updates=%s reused_common_prefix=yes\n' "$SEED" "$arm" "$branch_tag" "$target" > "$branch_dir/status.txt"
      continue
    fi
    wait_for_gpu_memory
    low=$((branch * 250))
    high=$((low + 250))
    if [ "$branch" -eq 3 ]; then high=1000; fi
    cat > "$branch_dir/command.txt" <<EOF
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU_UUID PYTHONPATH=$PATCH:$BASE/runs/formal_baseline_20261022/runtime $PYTHON $TRAINER --train_data_dir $DATA --model_config_name_or_path $MODEL --resolution 32 --num_iters $target --train_batch_size 64 --gradient_accumulation_steps 1 --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon --kd_low $low --kd_high $high --kd_global_ratio 0.4 --checkpointing_steps 2000 --checkpoints_total_limit 2 --smoke_test --use_ema --add_lora_layer --logger none --dataloader_num_workers 0 --seed $SEED --resume_from_checkpoint latest --output_dir $output
EOF
    started_epoch=$(date +%s)
    started_utc=$(date -Is)
    env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH:$BASE/runs/formal_baseline_20261022/runtime" "$PYTHON" "$TRAINER" \
      --train_data_dir "$DATA" --model_config_name_or_path "$MODEL" --resolution 32 --num_iters "$target" \
      --train_batch_size 64 --gradient_accumulation_steps 1 --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 \
      --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon --kd_low "$low" --kd_high "$high" \
      --kd_global_ratio 0.4 --checkpointing_steps 2000 --checkpoints_total_limit 2 --smoke_test --use_ema --add_lora_layer \
      --logger none --dataloader_num_workers 0 --seed "$SEED" --resume_from_checkpoint latest --output_dir "$output" \
      > "$branch_dir/train.log" 2>&1 &
    trainer_pid=$!
    (
      while kill -0 "$trainer_pid" 2>/dev/null; do
        nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -c 10 2>/dev/null | awk -v pid="$trainer_pid" '/^#/ || NF < 5 { next } $2 == pid { printf "%d,%s,%s,%s\n", systime(), $2, $4, $5; fflush() }'
      done
    ) > "$branch_dir/pmon_process.csv" &
    pmon_pid=$!
    (
      while kill -0 "$trainer_pid" 2>/dev/null; do
        timestamp=$(date -Is)
        nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F '[, ]+' -v pid="$trainer_pid" -v ts="$timestamp" '$1 == pid { print ts ",pid=" $1 ",used_memory_mib=" $2 }' >> "$branch_dir/process_memory.csv"
        sleep 30
      done
    ) &
    memory_monitor_pid=$!
    if wait "$trainer_pid"; then train_status=0; else train_status=$?; fi
    wait "$pmon_pid" 2>/dev/null || true
    wait "$memory_monitor_pid" 2>/dev/null || true
    finished_utc=$(date -Is)
    elapsed_seconds=$(( $(date +%s) - started_epoch ))
    printf 'started_utc=%s\nfinished_utc=%s\nelapsed_wall_seconds=%s\nexit_status=%s\ntarget_updates=%s\n' "$started_utc" "$finished_utc" "$elapsed_seconds" "$train_status" "$target" > "$branch_dir/time.txt"
    if [ "$train_status" -ne 0 ]; then
      printf '%s failed: %s branch %s exit=%s.\n' "$(date -Is)" "$arm" "$branch_tag" "$train_status" >> "$ARM_ROOT/sequence.log"
      exit "$train_status"
    fi
    if [ ! -s "$output/checkpoint-$target/unet_ema_lora/diffusion_pytorch_model.bin" ]; then
      printf '%s completed without final checkpoint: %s branch %s target=%s.\n' "$(date -Is)" "$arm" "$branch_tag" "$target" >> "$ARM_ROOT/sequence.log"
      exit 1
    fi
    printf 'COMPLETE seed=%s arm=%s branch=%s target_updates=%s\n' "$SEED" "$arm" "$branch_tag" "$target" > "$branch_dir/status.txt"
    printf '%s completed %s branch %s at %s updates.\n' "$(date -Is)" "$arm" "$branch_tag" "$target" >> "$ARM_ROOT/sequence.log"
  done
done
printf '%s all four seed-%s allocation arms completed.\n' "$(date -Is)" "$SEED" >> "$ARM_ROOT/sequence.log"
