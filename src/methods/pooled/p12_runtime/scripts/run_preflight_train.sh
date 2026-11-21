#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
P12="$ROOT/deliverables/DEME_EMA_POOLED_CONTROL_P12_20261110"
P10="$ROOT/deliverables/DEME_BASE_SENSITIVITY_20261108"
EXPERIMENT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
FIXED="$ROOT/deliverables/P06_20261020_01/source/patched"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$P12/scripts/train_pooled_deme.py"
BASE="$P10/assets/ema_converted_base"
DATA="$EXPERIMENT/assets/cifar10/cifar10_imagefolder_train"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
SEED=20261110
FIRST="$P12/runs/preflight_train"
RESUMED="$P12/runs/preflight_resume"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED${PYTHONPATH:+:$PYTHONPATH}"

for path in "$FIRST" "$RESUMED"; do
  if [[ -e "$path" ]]; then echo "Refusing to overwrite preflight output: $path" >&2; exit 2; fi
done

COMMON=(
  --train_data_dir "$DATA" --model_config_name_or_path "$BASE" --resolution 32
  --num_iters 2 --train_batch_size 16 --gradient_accumulation_steps 4
  --learning_rate 0.0002 --lr_scheduler cosine --lr_warmup_steps 500
  --adam_beta1 0.95 --adam_beta2 0.999 --adam_weight_decay 1e-6 --adam_epsilon 1e-8
  --seed "$SEED" --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon
  --kd_low 0 --kd_high 1000 --kd_global_ratio 0.4 --pooled_timestep_sampling
  --checkpointing_steps 1 --checkpoints_total_limit 2 --smoke_test --use_ema
  --add_lora_layer --full_unet_finetune --mixed_precision no --logger none
  --dataloader_num_workers 0
)

free=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
if (( free < 4000 )); then echo "Preflight needs the previously established 4 GiB free-memory floor; current=$free MiB" >&2; exit 3; fi
mkdir -p "$FIRST/output"
printf '%q ' "$PYTHON" "$TRAINER" "${COMMON[@]}" --output_dir "$FIRST/output" > "$FIRST/command.txt"
printf '\n' >> "$FIRST/command.txt"
/usr/bin/time -p "$PYTHON" -u "$TRAINER" "${COMMON[@]}" --output_dir "$FIRST/output" 2>&1 | tee "$FIRST/train.log"
[[ -s "$FIRST/output/checkpoint-1/unet_ema_lora/diffusion_pytorch_model.bin" ]]
[[ -s "$FIRST/output/checkpoint-2/unet_ema_lora/diffusion_pytorch_model.bin" ]]

mkdir -p "$RESUMED/output"
cp -a "$FIRST/output/checkpoint-1" "$RESUMED/output/checkpoint-1"
printf '%q ' "$PYTHON" "$TRAINER" "${COMMON[@]}" --output_dir "$RESUMED/output" --resume_from_checkpoint latest > "$RESUMED/command.txt"
printf '\n' >> "$RESUMED/command.txt"
/usr/bin/time -p "$PYTHON" -u "$TRAINER" "${COMMON[@]}" --output_dir "$RESUMED/output" --resume_from_checkpoint latest 2>&1 | tee "$RESUMED/train.log"
[[ -s "$RESUMED/output/checkpoint-2/unet_ema_lora/diffusion_pytorch_model.bin" ]]
grep -q 'Resuming from checkpoint checkpoint-1' "$RESUMED/train.log"
grep -q 'OPTIMIZER_UPDATE step=2 ' "$RESUMED/train.log"
sha256sum "$FIRST/output/checkpoint-1/unet_ema_lora/diffusion_pytorch_model.bin" \
  "$FIRST/output/checkpoint-2/unet_ema_lora/diffusion_pytorch_model.bin" \
  "$RESUMED/output/checkpoint-2/unet_ema_lora/diffusion_pytorch_model.bin" > "$P12/runs/preflight_checkpoint_hashes.txt"
printf 'PREFLIGHT_COMPLETE updates=2 resume_from=checkpoint-1 seed=%s\n' "$SEED" > "$P12/runs/preflight_train/status.txt"
