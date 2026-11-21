#!/usr/bin/env python3
"""Exercise full DeMe checkpoint loading, task-vector merge, and one DDIM sample."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
CHECKPOINT = ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/full_finetune_smoke/branch_00_fp32/checkpoint-3/unet_ema_lora/diffusion_pytorch_model.bin"
OUTPUT_DIR = ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/full_finetune_smoke/merge_validation"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    import sys

    source = ROOT / "deliverables/P06_20261020_01/source/patched"
    sys.path.insert(0, str(source))
    from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline
    from merge import learn_addition

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    merged_dir = OUTPUT_DIR / "merged"
    merged_path = merged_dir / "diffusion_pytorch_model.bin"
    learn_addition(str(MODEL_DIR), [str(CHECKPOINT)], str(merged_dir), weights=(1.0,))

    checkpoint_state = torch.load(str(CHECKPOINT), map_location="cpu")
    merged_model = torch.load(str(merged_path), map_location="cpu")
    merged_state = merged_model.state_dict()
    if set(checkpoint_state) != set(merged_state):
        raise RuntimeError("merged model key set differs from the full fine-tuned checkpoint")
    max_merge_reconstruction_error = max(
        float((merged_state[key].float() - checkpoint_state[key].float()).abs().max())
        for key in checkpoint_state
        if torch.is_floating_point(checkpoint_state[key])
    )

    source_pipe = DDPMPipeline.from_pretrained(str(MODEL_DIR), local_files_only=True)
    source_pipe.unet.add_adapters()
    base_state = source_pipe.unet.state_dict()
    changed_backbone = 0
    changed_projection = 0
    max_backbone_delta = 0.0
    max_projection_delta = 0.0
    for key, value in checkpoint_state.items():
        if not torch.is_floating_point(value):
            continue
        delta = (value.float() - base_state[key].float()).abs()
        if key.startswith("adapter_list."):
            changed_projection += int(torch.count_nonzero(delta).item() > 0)
            max_projection_delta = max(max_projection_delta, float(delta.max()))
        else:
            changed_backbone += int(torch.count_nonzero(delta).item() > 0)
            max_backbone_delta = max(max_backbone_delta, float(delta.max()))
    del source_pipe, checkpoint_state, merged_state, base_state

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Sampling must use only the authorized visible GPU")
    device = torch.device("cuda:0")
    scheduler = DDIMScheduler.from_pretrained(
        str(MODEL_DIR), subfolder="scheduler", local_files_only=True
    )
    pipeline = DDIMPipeline(unet=merged_model, scheduler=scheduler).to(device)
    pipeline.set_progress_bar_config(disable=True)
    output = pipeline(
        batch_size=1,
        num_inference_steps=50,
        generator=torch.Generator(device=device).manual_seed(20261028),
        output_type="pil",
    ).images[0]
    sample_path = OUTPUT_DIR / "merged_full_unet_sample.png"
    output.save(sample_path)
    pixels = np.asarray(output, dtype=np.uint8)
    result = {
        "status": "completed",
        "source_checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "merge_formula": "theta0 + 1.0 * (theta_branch0 - theta0)",
        "merge_load_strict": True,
        "merge_reconstruction_max_abs_error": max_merge_reconstruction_error,
        "changed_backbone_tensors_vs_pretrained": changed_backbone,
        "changed_projection_tensors_vs_identity": changed_projection,
        "max_backbone_delta": max_backbone_delta,
        "max_projection_delta": max_projection_delta,
        "sampling": {
            "steps": 50,
            "scheduler": "DDIMScheduler",
            "seed": 20261028,
            "image_size": list(output.size),
            "mode": output.mode,
            "pixel_min": int(pixels.min()),
            "pixel_max": int(pixels.max()),
            "sha256": sha256(sample_path),
            "path": str(sample_path),
        },
    }
    (OUTPUT_DIR / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
