#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
P13="$ROOT/deliverables/DEME_L2SP_TRAINING_P13_20261111"
P10="$ROOT/deliverables/DEME_BASE_SENSITIVITY_20261108"
EXPERIMENT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
FIXED="$ROOT/deliverables/P06_20261020_01/source/patched"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$P13/scripts/train_l2sp_deme.py"
P10_TRAINER="$ROOT/deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py"
BASE="$P10/assets/ema_converted_base"
DATA="$EXPERIMENT/assets/cifar10/cifar10_imagefolder_train"
RUN="$P13/runs/formal_l2sp_baseline"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
MIN_FREE_MIB=4000
TRAIN_SEED=20261028

PREFLIGHT="$P13/runs/preflight_b0/status.txt"
grep -q '^PREFLIGHT_COMPLETE updates=200 ' "$PREFLIGHT" || {
  echo "The 200-update L2-SP preflight has not passed; formal training will not start." >&2
  exit 2
}
for required in "$PYTHON" "$TRAINER" "$BASE/config.json" "$BASE/diffusion_pytorch_model.bin" \
  "$BASE/scheduler_config.json" "$DATA/metadata.jsonl" "$DATA/dataset_manifest.json"; do
  [[ -s "$required" ]] || { echo "Required P10 asset is missing: $required" >&2; exit 2; }
done

mkdir -p "$RUN"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED${PYTHONPATH:+:$PYTHONPATH}"

hash_tmp="$RUN/source_sha256.current.txt"
sha256sum "$TRAINER" "$P10_TRAINER" "$FIXED/deme_contracts.py" \
  "$P10/assets/ema_converted_base/p10_base_manifest.json" \
  "$BASE/diffusion_pytorch_model.bin" "$BASE/config.json" "$BASE/scheduler_config.json" \
  "$DATA/dataset_manifest.json" > "$hash_tmp"
if [[ -s "$RUN/source_sha256.txt" ]]; then
  cmp -s "$hash_tmp" "$RUN/source_sha256.txt" || {
    rm -f "$hash_tmp"
    echo "P13 code/base/data hashes changed; refusing to mix this formal run." >&2
    exit 2
  }
  rm -f "$hash_tmp"
else
  mv "$hash_tmp" "$RUN/source_sha256.txt"
fi

cat > "$RUN/run_config.current.txt" <<EOF
experiment=Full L2-SP-DeMe on P10 VainF EMA base
gpu_uuid=$GPU_UUID
upstream_P10_trainer_sha256=$(sha256sum "$P10_TRAINER" | awk '{print $1}')
base_sha256=$(sha256sum "$BASE/diffusion_pytorch_model.bin" | awk '{print $1}')
branches=B0:[0,250); B1:[250,500); B2:[500,750); B3:[750,1000)
updates_per_branch=20000; total_updates=80000; seed_per_branch=$TRAIN_SEED
anchor_lambda=1e-6; penalty=0.5*lambda*sum((trainable_student_parameter-initial_student_parameter)^2); no parameter-count normalization
anchor_scope=full Student U-Net plus 9 identity-initialized Channel-wise Projections; excludes Teacher, EMA shadows, optimizer state
effective_batch=64 nominal; microbatch=16; accumulation=4; FP32
optimizer=AdamW betas=(0.95,0.999), weight_decay=1e-6, eps=1e-8
learning_rate=2e-4; scheduler=cosine; warmup=500 per branch
consistency=unchanged P10 frozen-Teacher loss; probabilistic global timestep ratio=0.4
ema=enabled; evaluation uses final EMA expert parameters
checkpointing_steps=1000; checkpoints_total_limit=2; resume=latest full Accelerate state plus saved anchor_reference.pt
EOF
if [[ -s "$RUN/run_config.txt" ]]; then
  cmp -s "$RUN/run_config.current.txt" "$RUN/run_config.txt" || {
    rm -f "$RUN/run_config.current.txt"
    echo "P13 formal training configuration changed; refusing to mix this run." >&2
    exit 2
  }
  rm -f "$RUN/run_config.current.txt"
else
  mv "$RUN/run_config.current.txt" "$RUN/run_config.txt"
fi

branches=(
  "0 0 250"
  "1 250 500"
  "2 500 750"
  "3 750 1000"
)

for entry in "${branches[@]}"; do
  read -r index low high <<< "$entry"
  branch=$(printf 'branch_%02d' "$index")
  branch_dir="$RUN/$branch"
  out="$branch_dir/output"
  final="$out/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
  status="$branch_dir/status.txt"
  log="$branch_dir/train.log"
  mkdir -p "$out"
  if [[ -s "$status" ]] && grep -q '^COMPLETE updates=20000 ' "$status"; then
    [[ -s "$final" ]] || { echo "$branch completed marker lacks final EMA checkpoint" >&2; exit 2; }
    echo "$branch already complete; preserving existing result."
    continue
  fi

  while true; do
    free_mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
    [[ "$free_mib" =~ ^[0-9]+$ ]] || { echo "Could not read authorized GPU memory" >&2; exit 2; }
    if (( free_mib >= MIN_FREE_MIB )); then break; fi
    echo "Waiting before $branch: GPU0 free=${free_mib} MiB; no process will be stopped."
    sleep 60
  done

  nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$branch_dir/gpu_before.csv"
  if find "$out" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print -quit | grep -q .; then
    RESUME_ARGS=(--resume_from_checkpoint latest)
  else
    RESUME_ARGS=()
  fi
  ARGS=(
    --train_data_dir "$DATA"
    --model_config_name_or_path "$BASE"
    --resolution 32
    --num_iters 20000
    --train_batch_size 16
    --gradient_accumulation_steps 4
    --learning_rate 0.0002
    --lr_scheduler cosine
    --lr_warmup_steps 500
    --adam_beta1 0.95 --adam_beta2 0.999 --adam_weight_decay 1e-6 --adam_epsilon 1e-8
    --seed "$TRAIN_SEED"
    --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon
    --kd_low "$low" --kd_high "$high" --kd_global_ratio 0.4
    --anchor_lambda 1e-6
    --checkpointing_steps 1000 --checkpoints_total_limit 2
    --smoke_test --use_ema --add_lora_layer --full_unet_finetune
    --mixed_precision no --logger none --dataloader_num_workers 0
    --output_dir "$out"
    "${RESUME_ARGS[@]}"
  )
  {
    printf 'GPU_UUID=%s\nBRANCH=%s\nTIMESTEP_RANGE=[%s,%s)\nSEED=%s\nANCHOR_LAMBDA=1e-6\nBASE_SHA256=%s\n' \
      "$GPU_UUID" "$index" "$low" "$high" "$TRAIN_SEED" \
      "$(sha256sum "$BASE/diffusion_pytorch_model.bin" | awk '{print $1}')"
    printf '%q ' "$PYTHON" -u "$TRAINER" "${ARGS[@]}"
    printf '\n'
  } > "$branch_dir/command.txt"
  printf 'RUNNING branch=%s range=[%s,%s) started_utc=%s target_updates=20000 lambda=1e-6 seed=%s\n' \
    "$index" "$low" "$high" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$TRAIN_SEED" > "$status"
  set +e
  /usr/bin/time -p "$PYTHON" -u "$TRAINER" "${ARGS[@]}" 2>&1 | tee -a "$log"
  pipeline_status=("${PIPESTATUS[@]}")
  set -e
  train_rc=${pipeline_status[0]:-1}
  tee_rc=${pipeline_status[1]:-1}
  if (( train_rc != 0 || tee_rc != 0 )); then
    rc=$train_rc; (( rc != 0 )) || rc=$tee_rc
    printf 'FAILED branch=%s exit_code=%s failed_utc=%s\n' "$index" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status"
    exit "$rc"
  fi
  [[ -s "$final" ]] || { echo "$branch returned success without final EMA weights" >&2; exit 1; }
  nvidia-smi -i "$GPU_UUID" --query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu --format=csv > "$branch_dir/gpu_after.csv"
  final_hash=$(sha256sum "$final" | awk '{print $1}')
  anchor_hash=$(python -c "import json; print(json.load(open('$out/anchor_reference.json'))['logical_anchor_sha256'])")
  printf 'COMPLETE updates=20000 branch=%s range=[%s,%s) seed=%s lambda=1e-6 final_ema_sha256=%s anchor_sha256=%s finished_utc=%s\n' \
    "$index" "$low" "$high" "$TRAIN_SEED" "$final_hash" "$anchor_hash" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status"
done

for index in 0 1 2 3; do
  branch=$(printf 'branch_%02d' "$index")
  grep -q '^COMPLETE updates=20000 ' "$RUN/$branch/status.txt" || {
    echo "Formal P13 incomplete: $branch" >&2
    exit 1
  }
done
printf 'COMPLETE branches=4 updates=80000 lambda=1e-6 finished_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RUN/status.txt"
echo "All four L2-SP-DeMe branches completed."
