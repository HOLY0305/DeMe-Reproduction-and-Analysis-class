#!/usr/bin/env bash
set -euo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
BASE="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
RUN_ROOT="$BASE/runs/ma_ba_online_allocation_20261024/common_seed_20261032"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$BASE/runs/formal_baseline_20261022/runtime/train_unconditional_deme.py"
DATA="$BASE/assets/cifar10/cifar10_imagefolder_train"
MODEL="$BASE/assets/model/google-ddpm-cifar10-32-267b167"
PATCH="$ROOT/deliverables/P06_20261020_01/source/patched"
RUNTIME="$BASE/runs/formal_baseline_20261022/runtime"
SEED=20261032

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/sequence.lock"
if ! flock -n 9; then
  printf '%s another common-prefix sequencer holds the lock; exit.\n' "$(date -Is)" >> "$RUN_ROOT/sequence.log"
  exit 0
fi

for spec in '00 0 250' '01 250 500' '02 500 750' '03 750 1000'; do
  read -r branch low high <<< "$spec"
  branch_dir="$RUN_ROOT/branch_$branch"
  output="$branch_dir/output"
  final_checkpoint="$output/checkpoint-12000/unet_ema_lora/diffusion_pytorch_model.bin"
  mkdir -p "$branch_dir"
  if [ -s "$final_checkpoint" ] && [ -s "$branch_dir/status.txt" ] && rg -q 'target_updates=12000$' "$branch_dir/status.txt"; then
    printf '%s skip completed branch_%s.\n' "$(date -Is)" "$branch" >> "$RUN_ROOT/sequence.log"
    continue
  fi

  attempt=1
  while :; do
    free_mib=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free_mib" -ge 4900 ]; then break; fi
    printf '%s wait branch_%s: authorized GPU0 free=%s MiB (<4900).\n' "$(date -Is)" "$branch" "$free_mib" >> "$RUN_ROOT/sequence.log"
    sleep 60
  done

  log_file="$branch_dir/train_attempt_$(printf '%02d' "$attempt").log"
  command_file="$branch_dir/command.txt"
  resume_args=()
  if [ -d "$output" ]; then
    if find "$output" -maxdepth 1 -type d -name 'checkpoint-*' | grep -q .; then
      resume_args=(--resume_from_checkpoint latest)
    else
      printf '%s branch_%s has output but no resumable checkpoint; stop without deleting it.\n' "$(date -Is)" "$branch" >> "$RUN_ROOT/sequence.log"
      exit 1
    fi
  fi

  cat > "$command_file" <<EOF
CUDA_VISIBLE_DEVICES=$GPU_UUID PYTHONPATH=$PATCH:$RUNTIME $PYTHON $TRAINER --train_data_dir $DATA --model_config_name_or_path $MODEL --resolution 32 --num_iters 12000 --train_batch_size 64 --gradient_accumulation_steps 1 --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon --kd_low $low --kd_high $high --kd_global_ratio 0.4 --checkpointing_steps 1000 --checkpoints_total_limit 2 --smoke_test --use_ema --add_lora_layer --logger none --dataloader_num_workers 0 --seed $SEED ${resume_args[*]} --output_dir $output
EOF

  start_epoch=$(date +%s)
  start_time=$(date -Is)
  printf '%s start seed=%s branch_%s range=[%s,%s) free=%s MiB attempt=%s.\n' "$(date -Is)" "$SEED" "$branch" "$low" "$high" "$free_mib" "$attempt" >> "$RUN_ROOT/sequence.log"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH:$RUNTIME" \
    "$PYTHON" "$TRAINER" --train_data_dir "$DATA" --model_config_name_or_path "$MODEL" \
    --resolution 32 --num_iters 12000 --train_batch_size 64 --gradient_accumulation_steps 1 \
    --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 --ddpm_num_steps 1000 \
    --ddpm_beta_schedule linear --prediction_type epsilon --kd_low "$low" --kd_high "$high" \
    --kd_global_ratio 0.4 --checkpointing_steps 1000 --checkpoints_total_limit 2 --smoke_test \
    --use_ema --add_lora_layer --logger none --dataloader_num_workers 0 --seed "$SEED" \
    "${resume_args[@]}" --output_dir "$output" > "$log_file" 2>&1 &
  trainer_pid=$!

  (
    while kill -0 "$trainer_pid" 2>/dev/null; do
      nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -c 10 2>/dev/null \
        | awk -v pid="$trainer_pid" '/^#/ || NF < 5 { next } $2 == pid { printf "%d,%s,%s,%s\n", systime(), $2, $4, $5; fflush() }'
    done
  ) > "$branch_dir/pmon_process.csv" &
  pmon_pid=$!
  (
    while kill -0 "$trainer_pid" 2>/dev/null; do
      timestamp=$(date -Is)
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
        | awk -F '[, ]+' -v pid="$trainer_pid" -v ts="$timestamp" '$1 == pid { print ts ",pid=" $1 ",used_memory_mib=" $2 }' \
        >> "$branch_dir/process_memory.csv"
      sleep 30
    done
  ) &
  memory_pid=$!

  if wait "$trainer_pid"; then status=0; else status=$?; fi
  wait "$pmon_pid" 2>/dev/null || true
  wait "$memory_pid" 2>/dev/null || true
  end_time=$(date -Is)
  elapsed=$(( $(date +%s) - start_epoch ))
  printf 'started_utc=%s\nfinished_utc=%s\nelapsed_wall_seconds=%s\nexit_status=%s\ntarget_updates=12000\n' \
    "$start_time" "$end_time" "$elapsed" "$status" > "$branch_dir/time.txt"
  if [ "$status" -ne 0 ]; then
    printf '%s failed seed=%s branch_%s exit=%s; checkpoint preserved for resume.\n' "$(date -Is)" "$SEED" "$branch" "$status" >> "$RUN_ROOT/sequence.log"
    exit "$status"
  fi
  if [ ! -s "$final_checkpoint" ]; then
    printf '%s branch_%s exited 0 but final checkpoint missing.\n' "$(date -Is)" "$branch" >> "$RUN_ROOT/sequence.log"
    exit 1
  fi
  printf 'COMPLETE seed=%s branch=%s target_updates=12000\n' "$SEED" "$branch" > "$branch_dir/status.txt"
  printf '%s complete branch_%s.\n' "$(date -Is)" "$branch" >> "$RUN_ROOT/sequence.log"
done

printf 'COMPLETE seed=%s common_prefix=4x12000\n' "$SEED" > "$RUN_ROOT/common_prefix.status"
printf '%s all common-prefix branches completed.\n' "$(date -Is)" >> "$RUN_ROOT/sequence.log"
