#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/raid/huanghonglin/workspace/Generative
P15="$ROOT/deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$P15/scripts/train_minsnr_deme.py"
BASE="$ROOT/deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base"
DATA="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_train"
OUT="$P15/runs/preflight_minsnr5/branch_00/output"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$ROOT/deliverables/P06_20261020_01/source/patched${PYTHONPATH:+:$PYTHONPATH}"
free_mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
[[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= 4000 )) || { echo "Preflight requires >=4000 MiB free on authorized GPU; observed ${free_mib:-unknown}" >&2; exit 3; }
mkdir -p "$(dirname "$OUT")"
args=(
  --train_data_dir "$DATA" --model_config_name_or_path "$BASE" --resolution 32
  --num_iters 5
  --train_batch_size 16 --gradient_accumulation_steps 4
  --learning_rate 0.0002 --lr_scheduler cosine --lr_warmup_steps 500
  --seed 20261028 --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon
  --kd_low 0 --kd_high 250 --kd_global_ratio 0.4 --min_snr_gamma 5
  --checkpointing_steps 2 --checkpoints_total_limit 3 --smoke_test
  --use_ema --add_lora_layer --full_unet_finetune --logger none
  --dataloader_num_workers 0 --output_dir "$OUT"
)
printf '%q ' "$PYTHON" -u "$TRAINER" "${args[@]}" > "$P15/runs/preflight_minsnr5/command_initial.txt"
printf '\n' >> "$P15/runs/preflight_minsnr5/command_initial.txt"
/usr/bin/time -p "$PYTHON" -u "$TRAINER" "${args[@]}" 2>&1 | tee "$P15/runs/preflight_minsnr5/train_initial.log"
[[ -s "$OUT/checkpoint-4/unet_ema_lora/diffusion_pytorch_model.bin" ]]
[[ -s "$OUT/checkpoint-5/unet_ema_lora/diffusion_pytorch_model.bin" ]]
resume_args=("${args[@]}" --resume_from_checkpoint checkpoint-4)
printf '%q ' "$PYTHON" -u "$TRAINER" "${resume_args[@]}" > "$P15/runs/preflight_minsnr5/command_resume.txt"
printf '\n' >> "$P15/runs/preflight_minsnr5/command_resume.txt"
/usr/bin/time -p "$PYTHON" -u "$TRAINER" "${resume_args[@]}" 2>&1 | tee "$P15/runs/preflight_minsnr5/train_resume.log"
rg -q 'OPTIMIZER_UPDATE step=5 ' "$P15/runs/preflight_minsnr5/train_resume.log"
[[ -s "$OUT/checkpoint-5/unet_ema_lora/diffusion_pytorch_model.bin" ]]
echo "PREFLIGHT_COMPLETE target_updates=5 resume_from=checkpoint-4 gamma=5"
