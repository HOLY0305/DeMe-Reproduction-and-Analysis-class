#!/usr/bin/env bash
set -euo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
authorized_uuid=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
run_root="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/ma_ba_online_allocation_20261024/common_seed_20261031"
trainer="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/runtime/train_unconditional_deme.py"
python_bin="$ROOT/P06_20261020_01/env/bin/python"
data_dir="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_train"
model_dir="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
patch_dir="$ROOT/deliverables/P06_20261020_01/source/patched"

# Branch 0 is already running in session 19682 (trainer PID 3689747).
while kill -0 3689747 2>/dev/null; do sleep 30; done
if [ ! -s "$run_root/branch_00/output/checkpoint-12000/unet_ema_lora/diffusion_pytorch_model.bin" ]; then
  printf '%s branch_00 did not produce the 12000-step EMA checkpoint; stopping.\n' "$(date -Is)" >> "$run_root/sequence.log"
  exit 1
fi
printf 'COMPLETE seed=20261031 branch=0 target_updates=12000\n' > "$run_root/branch_00/status.txt"

for spec in '01 250 500' '02 500 750' '03 750 1000'; do
  read -r branch low high <<< "$spec"
  branch_dir="$run_root/branch_$branch"
  output_dir="$branch_dir/output"
  log_file="$branch_dir/train_attempt_01.log"
  mkdir -p "$branch_dir"
  if [ -e "$output_dir" ]; then
    printf '%s branch_%s output already exists; refusing to overwrite.\n' "$(date -Is)" "$branch" >> "$run_root/sequence.log"
    exit 2
  fi
  while :; do
    free_mib=$(nvidia-smi --id="$authorized_uuid" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free_mib" -ge 4900 ]; then break; fi
    printf '%s waiting for authorized GPU memory: %s MiB free.\n' "$(date -Is)" "$free_mib" >> "$run_root/sequence.log"
    sleep 60
  done
  printf '%s starting branch_%s (%s,%s), free=%s MiB.\n' "$(date -Is)" "$branch" "$low" "$high" "$free_mib" >> "$run_root/sequence.log"
  printf 'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%s PYTHONPATH=%s:%s %s %s --train_data_dir %s --model_config_name_or_path %s --resolution 32 --num_iters 12000 --train_batch_size 64 --gradient_accumulation_steps 1 --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon --kd_low %s --kd_high %s --kd_global_ratio 0.4 --checkpointing_steps 1000 --checkpoints_total_limit 2 --smoke_test --use_ema --add_lora_layer --logger none --dataloader_num_workers 0 --seed 20261031 --output_dir %s\n' "$authorized_uuid" "$patch_dir" "$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/runtime" "$python_bin" "$trainer" "$data_dir" "$model_dir" "$low" "$high" "$output_dir" > "$branch_dir/command.txt"
  started_epoch=$(date +%s)
  started_utc=$(date -Is)
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$authorized_uuid" PYTHONPATH="$patch_dir:$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/runtime" "$python_bin" "$trainer" --train_data_dir "$data_dir" --model_config_name_or_path "$model_dir" --resolution 32 --num_iters 12000 --train_batch_size 64 --gradient_accumulation_steps 1 --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon --kd_low "$low" --kd_high "$high" --kd_global_ratio 0.4 --checkpointing_steps 1000 --checkpoints_total_limit 2 --smoke_test --use_ema --add_lora_layer --logger none --dataloader_num_workers 0 --seed 20261031 --output_dir "$output_dir" > "$log_file" 2>&1 &
  trainer_pid=$!
  nvidia-smi pmon -i "$authorized_uuid" -s u -d 1 -c 4000 | awk -v pid="$trainer_pid" '/^#/ { next } $2 == pid { printf "%d,%s,%s,%s\n", systime(), $2, $4, $5; fflush() }' > "$branch_dir/pmon_process.csv" &
  (
    while kill -0 "$trainer_pid" 2>/dev/null; do
      timestamp=$(date -Is)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F '[, ]+' -v pid="$trainer_pid" -v ts="$timestamp" '$1 == pid { print ts ",pid=" $1 ",used_memory_mib=" $2 }' >> "$branch_dir/process_memory.csv"
      sleep 30
    done
  ) &
  memory_monitor_pid=$!
  if wait "$trainer_pid"; then
    train_status=0
  else
    train_status=$?
  fi
  wait "$memory_monitor_pid" || true
  finished_utc=$(date -Is)
  elapsed_seconds=$(( $(date +%s) - started_epoch ))
  printf 'started_utc=%s\nfinished_utc=%s\nelapsed_wall_seconds=%s\nexit_status=%s\n' "$started_utc" "$finished_utc" "$elapsed_seconds" "$train_status" > "$branch_dir/time.txt"
  if [ "$train_status" -ne 0 ]; then exit "$train_status"; fi
  if [ ! -s "$output_dir/checkpoint-12000/unet_ema_lora/diffusion_pytorch_model.bin" ]; then
    printf '%s branch_%s exited without final EMA checkpoint.\n' "$(date -Is)" "$branch" >> "$run_root/sequence.log"
    exit 1
  fi
  printf 'COMPLETE seed=20261031 branch=%s target_updates=12000\n' "$branch" > "$branch_dir/status.txt"
  printf '%s completed branch_%s.\n' "$(date -Is)" "$branch" >> "$run_root/sequence.log"
done
printf '%s all common-prefix branches completed.\n' "$(date -Is)" >> "$run_root/sequence.log"
