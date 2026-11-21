#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/raid/huanghonglin/workspace/Generative
P13="$ROOT/deliverables/DEME_L2SP_TRAINING_P13_20261111"
P10="$ROOT/deliverables/DEME_BASE_SENSITIVITY_20261108"
EXPERIMENT="$ROOT/deliverables/DEME_REAL_EXPERIMENT_20261022"
FIXED="$ROOT/deliverables/P06_20261020_01/source/patched"
PYTHON="$ROOT/P06_20261020_01/env/bin/python"
TRAINER="$P13/scripts/train_l2sp_deme.py"
BASE="$P10/assets/ema_converted_base"
DATA="$EXPERIMENT/assets/cifar10/cifar10_imagefolder_train"
OUT="$P13/runs/preflight_b0/output"
LOG="$P13/runs/preflight_b0"
GPU_UUID=GPU-a413347d-e341-ea31-7b08-2edac0221c5b

for required in "$PYTHON" "$TRAINER" "$BASE/config.json" "$BASE/diffusion_pytorch_model.bin" \
  "$BASE/scheduler_config.json" "$DATA/metadata.jsonl" "$DATA/dataset_manifest.json"; do
  [[ -s "$required" ]] || { echo "Required P10 asset is missing: $required" >&2; exit 2; }
done
[[ ! -e "$LOG/status.txt" ]] || { echo "P13 preflight already exists; refusing to overwrite it." >&2; exit 2; }
mkdir -p "$OUT" "$LOG"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
export PYTHONPATH="$FIXED${PYTHONPATH:+:$PYTHONPATH}"

while true; do
  free_mib=$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r ')
  [[ "$free_mib" =~ ^[0-9]+$ ]] || { echo "Could not read authorized GPU memory" >&2; exit 2; }
  if (( free_mib >= 4000 )); then break; fi
  echo "Waiting for authorized GPU0 memory (free=${free_mib} MiB); no process will be stopped."
  sleep 60
done

sha256sum "$TRAINER" "$FIXED/deme_contracts.py" "$BASE/diffusion_pytorch_model.bin" \
  "$BASE/config.json" "$BASE/scheduler_config.json" "$DATA/dataset_manifest.json" > "$LOG/source_sha256.txt"
cat > "$LOG/run_config.txt" <<EOF
experiment=L2-SP-DeMe preflight; B0 [0,250)
anchor_lambda=1e-6; penalty=0.5*lambda*sum((student_parameter-initial_student_parameter)^2)
preflight_total_optimizer_updates=200; phase_1=100; phase_2=resume+100; no FID
base=VainF EMA P10; base_sha256=$(sha256sum "$BASE/diffusion_pytorch_model.bin" | awk '{print $1}')
seed=20261028; microbatch=16; gradient_accumulation=4; FP32
scheduler_horizon=200 for both phases; warmup=500
EOF

COMMON=(
  --train_data_dir "$DATA"
  --model_config_name_or_path "$BASE"
  --resolution 32
  --train_batch_size 16
  --gradient_accumulation_steps 4
  --learning_rate 0.0002
  --lr_scheduler cosine
  --lr_warmup_steps 500
  --lr_total_steps 200
  --adam_beta1 0.95 --adam_beta2 0.999 --adam_weight_decay 1e-6 --adam_epsilon 1e-8
  --seed 20261028
  --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon
  --kd_low 0 --kd_high 250 --kd_global_ratio 0.4
  --anchor_lambda 1e-6
  --checkpointing_steps 100 --checkpoints_total_limit 2
  --smoke_test --use_ema --add_lora_layer --full_unet_finetune
  --mixed_precision no --logger none --dataloader_num_workers 0
  --output_dir "$OUT"
)

PHASE1=("${COMMON[@]}" --num_iters 100)
PHASE2=("${COMMON[@]}" --num_iters 200 --resume_from_checkpoint latest)
printf '%q ' "$PYTHON" -u "$TRAINER" "${PHASE1[@]}" > "$LOG/phase1_command.txt"
printf '\n' >> "$LOG/phase1_command.txt"
printf '%q ' "$PYTHON" -u "$TRAINER" "${PHASE2[@]}" > "$LOG/phase2_command.txt"
printf '\n' >> "$LOG/phase2_command.txt"
printf 'RUNNING started_utc=%s target_updates=200 lambda=1e-6\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOG/status.txt"

set +e
"$PYTHON" -u "$TRAINER" "${PHASE1[@]}" 2>&1 | tee "$LOG/phase1.log"
rc1=${PIPESTATUS[0]}
set -e
if (( rc1 != 0 )) || [[ ! -s "$OUT/checkpoint-100/unet_ema_lora/diffusion_pytorch_model.bin" ]]; then
  printf 'FAILED phase=1 exit_code=%s\n' "$rc1" > "$LOG/status.txt"
  exit "${rc1:-1}"
fi

set +e
"$PYTHON" -u "$TRAINER" "${PHASE2[@]}" 2>&1 | tee "$LOG/phase2.log"
rc2=${PIPESTATUS[0]}
set -e
if (( rc2 != 0 )) || [[ ! -s "$OUT/checkpoint-200/unet_ema_lora/diffusion_pytorch_model.bin" ]]; then
  printf 'FAILED phase=2 exit_code=%s\n' "$rc2" > "$LOG/status.txt"
  exit "${rc2:-1}"
fi

"$PYTHON" - "$LOG" <<'PY'
import json, math, re, sys
from pathlib import Path
run=Path(sys.argv[1]); out=run/'output'
phase1=(run/'phase1.log').read_text(errors='replace')
phase2=(run/'phase2.log').read_text(errors='replace')
combined=phase1+'\n'+phase2
records=re.findall(r'OPTIMIZER_UPDATE step=(\d+) elapsed_seconds=([0-9.]+) noise_loss=([0-9.eE+-]+) consistency_loss=([0-9.eE+-]+) anchor_squared_distance=([0-9.eE+-]+) anchor_loss=([0-9.eE+-]+) anchor_grad_l2=([0-9.eE+-]+) total_loss=([0-9.eE+-]+)',combined)
if len(records)!=200 or int(records[0][0])!=1 or int(records[-1][0])!=200:
    raise SystemExit(f'Expected optimizer updates 1..200, got {len(records)} records')
if 'Resuming from checkpoint checkpoint-100' not in phase2:
    raise SystemExit('Phase 2 did not resume checkpoint-100')
initial=re.search(r'L2SP_INITIAL_CHECK lambda=([^ ]+) initial_squared_distance=([^ ]+) initial_anchor_loss=([^ ]+)',phase1)
if not initial or float(initial.group(2))!=0.0 or float(initial.group(3))!=0.0:
    raise SystemExit(f'Initial L2-SP penalty was not zero: {initial.groups() if initial else None}')
values=[[float(v) for v in r[1:]] for r in records]
if any(not math.isfinite(v) for row in values for v in row):
    raise SystemExit('Non-finite preflight losses or anchor diagnostics')
anchor_losses=[float(r[5]) for r in records]
anchor_grads=[float(r[6]) for r in records]
if max(anchor_losses)<=0.0 or max(anchor_grads)<=0.0:
    raise SystemExit('L2-SP term/gradient was not detectably positive after updates')
metadata=json.loads((out/'anchor_reference.json').read_text())
if metadata['anchor_parameter_count']!=36237827 or metadata['anchor_tensor_count']<300:
    raise SystemExit(f'Unexpected anchor scope: {metadata}')
report={
 'status':'passed','branch':'B0 [0,250)','lambda':1e-6,
 'optimizer_updates':len(records),'phase1_updates':100,'phase2_resumed_updates':100,
 'resumed_from_checkpoint':'checkpoint-100','checkpoint_100_exists':(out/'checkpoint-100/unet_ema_lora/diffusion_pytorch_model.bin').is_file(),
 'checkpoint_200_exists':(out/'checkpoint-200/unet_ema_lora/diffusion_pytorch_model.bin').is_file(),
 'initial_squared_distance':float(initial.group(2)),'initial_anchor_loss':float(initial.group(3)),
 'max_observed_anchor_loss':max(anchor_losses),'max_anchor_gradient_l2':max(anchor_grads),
 'final_anchor_loss':anchor_losses[-1],'final_anchor_gradient_l2':anchor_grads[-1],
 'anchor_tensor_count':metadata['anchor_tensor_count'],'anchor_parameter_count':metadata['anchor_parameter_count'],
 'logical_anchor_sha256':metadata['logical_anchor_sha256'],
 'phase2_first_step_anchor_reference_loaded':True,
 'all_losses_finite':True,'fid_run':False,
}
(run/'preflight_result.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
PY

checkpoint_hash=$(sha256sum "$OUT/checkpoint-200/unet_ema_lora/diffusion_pytorch_model.bin" | awk '{print $1}')
printf 'PREFLIGHT_COMPLETE updates=200 resumed_at=100 lambda=1e-6 checkpoint_sha256=%s\n' "$checkpoint_hash" > "$LOG/status.txt"
