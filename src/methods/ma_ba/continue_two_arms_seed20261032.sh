#!/usr/bin/env bash
set -euo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
BASE="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
EXP="$BASE/runs/ma_ba_online_allocation_20261024"
SEED=20261032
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
flock -n 9 || { echo "$(date -Is) another continuation owns the lock." >> "$ARM_ROOT/sequence.log"; exit 0; }

while [ ! -s "$ALLOCATION" ]; do
  if rg -q 'stopped_signal_unstable|failed seed=20261032' "$COMMON/sequence.log" "$COMMON/evaluation_profiles/merge_signal.log" 2>/dev/null; then
    echo "$(date -Is) no stable signal; no continuation arms started." >> "$ARM_ROOT/sequence.log"
    exit 0
  fi
  sleep 60
done
rg -q '"status": "locked_before_final_fid"' "$ALLOCATION" || exit 0

for arm in equal merge_aware; do
  for branch in 0 1 2 3; do
    tag=$(printf '%02d' "$branch")
    branch_dir="$ARM_ROOT/$arm/branch_$tag"
    output="$branch_dir/output"
    common_ckpt="$COMMON/branch_$tag/output/checkpoint-12000"
    target=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["final_branch_updates"][int(sys.argv[3])])' "$ALLOCATION" "$arm" "$branch")
    low=$((branch * 250)); high=$((low + 250))
    mkdir -p "$branch_dir" "$output"
    if [ -s "$branch_dir/status.txt" ] && rg -q "target_updates=$target$" "$branch_dir/status.txt"; then continue; fi
    [ -s "$common_ckpt/unet_ema_lora/diffusion_pytorch_model.bin" ] || { echo "Missing common checkpoint: $common_ckpt"; exit 1; }
    if [ ! -s "$output/checkpoint-12000/unet_ema_lora/diffusion_pytorch_model.bin" ]; then cp -a "$common_ckpt" "$output/checkpoint-12000"; fi
    if [ "$target" -le 12000 ]; then
      echo "COMPLETE seed=$SEED arm=$arm branch=$tag target_updates=$target reused_common_prefix=yes" > "$branch_dir/status.txt"
      continue
    fi
    if [ -s "$output/checkpoint-$target/unet_ema_lora/diffusion_pytorch_model.bin" ]; then
      echo "COMPLETE seed=$SEED arm=$arm branch=$tag target_updates=$target recovered_checkpoint=yes" > "$branch_dir/status.txt"
      continue
    fi
    while :; do
      free=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
      [ "$free" -ge 4900 ] && break
      echo "$(date -Is) waiting for GPU0: $free MiB free." >> "$ARM_ROOT/sequence.log"
      sleep 60
    done
    echo "$(date -Is) start arm=$arm branch=$tag target=$target free=$free MiB." >> "$ARM_ROOT/sequence.log"
    start=$(date +%s)
    start_iso=$(date -Is)
    env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH="$PATCH:$BASE/runs/formal_baseline_20261022/runtime" "$PYTHON" "$TRAINER" \
      --train_data_dir "$DATA" --model_config_name_or_path "$MODEL" --resolution 32 --num_iters "$target" \
      --train_batch_size 64 --gradient_accumulation_steps 1 --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 \
      --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon --kd_low "$low" --kd_high "$high" \
      --kd_global_ratio 0.4 --checkpointing_steps 1000 --checkpoints_total_limit 2 --smoke_test --use_ema --add_lora_layer \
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
    memory_pid=$!
    if wait "$trainer_pid"; then status=0; else status=$?; fi
    wait "$pmon_pid" 2>/dev/null || true
    wait "$memory_pid" 2>/dev/null || true
    printf 'started=%s\nfinished=%s\nelapsed_wall_seconds=%s\nexit_status=%s\ntarget_updates=%s\n' "$start_iso" "$(date -Is)" "$(( $(date +%s) - start ))" "$status" "$target" > "$branch_dir/time.txt"
    [ "$status" -eq 0 ] && [ -s "$output/checkpoint-$target/unet_ema_lora/diffusion_pytorch_model.bin" ] || { echo "Failed arm=$arm branch=$tag status=$status." >> "$ARM_ROOT/sequence.log"; exit 1; }
    echo "COMPLETE seed=$SEED arm=$arm branch=$tag target_updates=$target" > "$branch_dir/status.txt"
    echo "$(date -Is) completed arm=$arm branch=$tag target=$target." >> "$ARM_ROOT/sequence.log"
  done
done
echo "$(date -Is) both seed-$SEED arms completed." >> "$ARM_ROOT/sequence.log"
