#!/usr/bin/env python3
"""Run one fixed-latent DDIM trajectory through official or local loading paths."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"


def sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("official", "local"), required=True)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from diffusers import DDIMPipeline, DDIMScheduler, DDPMPipeline
    import diffusers.pipelines.ddim.pipeline_ddim as pipeline_ddim

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Numerical comparison expects the already authorized single GPU")
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    model_dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    if args.protocol == "official":
        pipe = DDIMPipeline.from_pretrained(
            str(MODEL), torch_dtype=model_dtype, local_files_only=True
        )
    else:
        source = DDPMPipeline.from_pretrained(
            str(MODEL), torch_dtype=model_dtype, local_files_only=True
        )
        scheduler = DDIMScheduler.from_pretrained(
            str(MODEL), subfolder="scheduler", local_files_only=True
        )
        pipe = DDIMPipeline(unet=source.unet, scheduler=scheduler)
        del source

    pipe = pipe.to(device)
    pipe.unet.eval()
    generator = torch.Generator(device="cpu").manual_seed(20261028)
    initial = torch.randn((1, 3, 32, 32), generator=generator, dtype=torch.float32)
    initial = initial.to(device=device, dtype=model_dtype)

    pipe.scheduler.set_timesteps(50, device=device)
    timesteps = pipe.scheduler.timesteps.detach().cpu().numpy().astype(np.int64)
    first_timestep = pipe.scheduler.timesteps[0]
    with torch.inference_mode():
        first_prediction = pipe.unet(initial, first_timestep).sample
        first_step = pipe.scheduler.step(
            first_prediction, first_timestep, initial, eta=0.0
        ).prev_sample

    fixed_initial = initial.detach()

    def fixed_randn_tensor(shape, generator=None, device=None, dtype=None, **kwargs):
        if tuple(shape) != tuple(fixed_initial.shape):
            raise ValueError(f"unexpected latent shape {shape}")
        return fixed_initial.to(device=device, dtype=dtype).clone()

    pipeline_ddim.randn_tensor = fixed_randn_tensor
    with torch.inference_mode():
        images = pipe(
            batch_size=1,
            num_inference_steps=50,
            generator=torch.Generator(device=device).manual_seed(20261028),
            output_type="pil",
        ).images
    image_u8 = np.asarray(images[0], dtype=np.uint8)

    initial_np = initial.detach().cpu().numpy()
    pred_np = first_prediction.detach().float().cpu().numpy()
    first_step_np = first_step.detach().float().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        initial_noise=initial_np,
        timesteps=timesteps,
        first_unet_output=pred_np,
        first_scheduler_output=first_step_np,
        final_uint8=image_u8,
    )
    summary = {
        "protocol": args.protocol,
        "precision": args.dtype,
        "model_dir": str(MODEL),
        "unet_dtype": str(next(pipe.unet.parameters()).dtype),
        "scheduler_class": type(pipe.scheduler).__name__,
        "num_inference_steps": int(len(timesteps)),
        "first_timesteps": timesteps[:5].tolist(),
        "last_timesteps": timesteps[-5:].tolist(),
        "initial_noise_sha256": sha256(initial_np),
        "first_unet_output_sha256": sha256(pred_np),
        "first_scheduler_output_sha256": sha256(first_step_np),
        "final_uint8_sha256": sha256(image_u8),
        "final_uint8_shape": list(image_u8.shape),
        "final_uint8_min": int(image_u8.min()),
        "final_uint8_max": int(image_u8.max()),
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
