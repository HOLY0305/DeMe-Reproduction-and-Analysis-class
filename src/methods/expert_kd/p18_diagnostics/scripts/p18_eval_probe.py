#!/usr/bin/env python3
"""Compare fixed P11/P17 evaluation loaders and two in-memory P50 noise batches."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import p18_common as p
import torch
from diffusers import DDIMPipeline, DDIMScheduler
from PIL import Image


def import_p11():
    path = p.P11 / "scripts/run_p11_sampling.py"
    spec = importlib.util.spec_from_file_location("p18_p11_sampler_readonly", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import P11 sampler: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def png_bytes(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def image_stats(images, baseline=None):
    records = []
    import numpy as np
    for index, image in enumerate(images):
        raw = png_bytes(image)
        row = {"batch_image_index": index, "png_sha256": hashlib.sha256(raw).hexdigest(),
               "mode": image.mode, "size": list(image.size)}
        if baseline is not None:
            x = np.asarray(image.convert("RGB"), dtype=np.int16)
            y = np.asarray(baseline[index].convert("RGB"), dtype=np.int16)
            d = x - y
            row["max_abs_pixel_delta"] = int(abs(d).max())
            row["pixel_rmse"] = float((d.astype(np.float64) ** 2).mean() ** 0.5)
            row["pixel_arrays_equal"] = bool((d == 0).all())
        records.append(row)
    return records


def sampler_settings(pipe):
    pipe.scheduler.set_timesteps(50, device=torch.device("cuda:0"))
    return {
        "settings": dict(pipe.scheduler.config),
        "timesteps": [int(t) for t in pipe.scheduler.timesteps.detach().cpu().tolist()],
        "terminal_alpha_cumprod": float(pipe.scheduler.final_alpha_cumprod.detach().cpu()),
        "eta": 0.0,
        "clip_sample": bool(pipe.scheduler.config.clip_sample),
        "prediction_type": pipe.scheduler.config.prediction_type,
    }


def p17_root_pipe(p11_module, device):
    model = torch.load(p.STUDENT, map_location="cpu")
    model.eval()
    scheduler = DDIMScheduler.from_pretrained(str(p.BASE), local_files_only=True)
    pipe = DDIMPipeline(unet=model, scheduler=scheduler).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler.set_timesteps(50, device=device)
    return pipe


def fixed_outputs(pipe):
    torch.manual_seed(2026111903)
    torch.cuda.manual_seed_all(2026111903)
    gen = torch.Generator(device="cpu").manual_seed(2026111903)
    x = torch.randn((10, 3, 32, 32), generator=gen, dtype=torch.float32).to("cuda:0")
    ts = torch.tensor([0, 25, 125, 249, 250, 499, 500, 749, 750, 999], device="cuda:0", dtype=torch.long)
    with torch.inference_mode():
        y = p.extract_epsilon(pipe.unet(x, ts)).float().detach().cpu()
    return x.detach().cpu(), ts.detach().cpu(), y


def sample_two_batches(pipe, module, historical_noise, historical_samples):
    import numpy as np
    noise_matches = []
    generated = []
    for batch_index in range(2):
        noise_seed = 20261024 + batch_index
        noise_generator = torch.Generator(device="cuda:0").manual_seed(noise_seed)
        expected_noise = module.expected_noise_hash(noise_generator, torch.device("cuda:0"))
        generator = torch.Generator(device="cuda:0").manual_seed(noise_seed)
        with torch.inference_mode():
            output = pipe(batch_size=16, num_inference_steps=50, generator=generator, eta=0.0, output_type="pil")
        images = output.images
        if len(images) != 16:
            raise RuntimeError(f"P50 mini-probe batch produced {len(images)} images, expected 16")
        offset = 16 * batch_index
        hist = [Image.open(historical_samples / f"sample_{i:05d}.png").convert("RGB") for i in range(offset, offset + 16)]
        generated.append(images)
        noise_matches.append({
            "batch_index": batch_index, "seed": noise_seed, "expected_noise_sha256": expected_noise,
            "historical_noise_sha256": historical_noise.get(str(batch_index)),
            "matches_historical_noise": expected_noise == historical_noise.get(str(batch_index)),
            "historical_png_comparison": image_stats(images, hist),
        })
    return generated, noise_matches


def main():
    gpu = p.require_authorized_gpu(4000)
    p11 = import_p11()
    p11_result = p.read_json(p.P11_RESULT)
    historical_noise_path = Path(p11_result["noise_hashes"])
    historical_noise = p.read_json(historical_noise_path)["noise_sha256_by_batch"]
    historical_samples = Path(p11_result["samples_dir"])
    device = torch.device("cuda:0")
    base_config_path = p.BASE / "scheduler_config.json"
    subfolder_config_path = p.BASE / "scheduler/scheduler_config.json"

    records = {"status": "PASS", "authorized_gpu_before": gpu, "P11_model_sha256": p.sha256_file(p.STUDENT),
               "fixed_forward_timesteps": [0, 25, 125, 249, 250, 499, 500, 749, 750, 999],
               "fixed_forward_input_seed": 2026111903,
               "paths": {"P11_original_loader": str((p.P11 / "scripts/run_p11_sampling.py").resolve()),
                         "P17_wrapper": str((p.P17 / "scripts/run_p17_fid50k.py").resolve()),
                         "P10_base_scheduler_root": str(base_config_path.resolve()),
                         "P11_declared_scheduler_subfolder": str(subfolder_config_path.resolve()),
                         "P11_declared_subfolder_exists": subfolder_config_path.is_file()},
               "P50_two_batch_noise_seed_rule": "20261024 + batch_index",
               "historical_P11_sample_comparison_available": historical_samples.is_dir() and len(list(historical_samples.glob("sample_*.png"))) >= 32}

    pipe_old = p11.load_pipe("scale", "0.5", "P50", device)
    old_settings = sampler_settings(pipe_old)
    old_x, old_t, old_pred = fixed_outputs(pipe_old)
    records["P11_original_loader"] = {"scheduler": old_settings, "epsilon_shape": list(old_pred.shape),
                                      "epsilon_finite": bool(torch.isfinite(old_pred).all()),
                                      "epsilon_sha256": hashlib.sha256(old_pred.contiguous().numpy().tobytes()).hexdigest()}
    old_samples, old_noise = sample_two_batches(pipe_old, p11, historical_noise, historical_samples)
    records["P11_original_loader"]["two_batch_noise_and_pngs"] = old_noise
    del pipe_old
    torch.cuda.empty_cache()

    pipe_new = p17_root_pipe(p11, device)
    new_settings = sampler_settings(pipe_new)
    new_x, new_t, new_pred = fixed_outputs(pipe_new)
    forward_diff = new_pred - old_pred
    records["P17_wrapper"] = {"scheduler": new_settings, "epsilon_shape": list(new_pred.shape),
                              "epsilon_finite": bool(torch.isfinite(new_pred).all()),
                              "epsilon_sha256": hashlib.sha256(new_pred.contiguous().numpy().tobytes()).hexdigest()}
    records["forward_comparison"] = {
        "inputs_equal": torch.equal(old_x, new_x) and torch.equal(old_t, new_t),
        "max_abs_epsilon_difference": float(forward_diff.abs().max()),
        "epsilon_rmse": float(forward_diff.square().mean().sqrt()),
        "epsilon_bitwise_equal": bool(torch.equal(old_pred, new_pred)),
        "shape_equal": old_pred.shape == new_pred.shape,
        "all_finite": bool(torch.isfinite(old_pred).all() and torch.isfinite(new_pred).all()),
    }
    new_samples, new_noise = sample_two_batches(pipe_new, p11, historical_noise, historical_samples)
    records["P17_wrapper"]["two_batch_noise_and_pngs"] = new_noise
    records["scheduler_comparison"] = {
        "config_equal": old_settings["settings"] == new_settings["settings"],
        "timesteps_equal": old_settings["timesteps"] == new_settings["timesteps"],
        "terminal_alpha_equal": old_settings["terminal_alpha_cumprod"] == new_settings["terminal_alpha_cumprod"],
        "root_config_sha256": p.sha256_file(base_config_path),
        "root_config_matches_historical_P11": p.sha256_file(base_config_path) == p11_result["scheduler_config_sha256"],
        "P11_result_scheduler_sha256": p11_result["scheduler_config_sha256"],
        "P17_A_scheduler_sha256": p.read_json(p.P17_FID["A"])["scheduler_config_sha256"],
        "P17_B_scheduler_sha256": p.read_json(p.P17_FID["B"])["scheduler_config_sha256"],
        "historical_P11_PNG_exact_match": all(
            row["pixel_arrays_equal"] for batch in old_noise for row in batch["historical_png_comparison"]
        ),
        "P17_wrapper_PNG_exact_match_to_historical_P11": all(
            row["pixel_arrays_equal"] for batch in new_noise for row in batch["historical_png_comparison"]
        ),
        "P11_vs_P17_generated_pngs_exact": all(
            image_stats(new_batch, old_batch)[i]["pixel_arrays_equal"]
            for old_batch, new_batch in zip(old_samples, new_samples) for i in range(16)
        ),
        "P11_original_noise_bank_match": all(x["matches_historical_noise"] for x in old_noise),
        "P17_wrapper_noise_bank_match": all(x["matches_historical_noise"] for x in new_noise),
    }
    for value in old_samples + new_samples:
        for image in value:
            image.close()
    for batch in old_noise + new_noise:
        for image in batch["historical_png_comparison"]:
            pass
    del pipe_new
    torch.cuda.empty_cache()

    scheduler_ok = (records["scheduler_comparison"]["config_equal"] and records["scheduler_comparison"]["timesteps_equal"]
                    and records["scheduler_comparison"]["terminal_alpha_equal"]
                    and records["scheduler_comparison"]["root_config_matches_historical_P11"])
    forward_ok = records["forward_comparison"]["shape_equal"] and records["forward_comparison"]["all_finite"] and records["forward_comparison"]["epsilon_bitwise_equal"]
    images_ok = records["scheduler_comparison"]["P11_vs_P17_generated_pngs_exact"] and records["scheduler_comparison"]["P17_wrapper_noise_bank_match"]
    records["status"] = "PASS" if scheduler_ok and forward_ok and images_ok else "MISMATCH"
    records["interpretation"] = (
        "P11 and P17 both run the same P11 checkpoint through equivalent 50-step DDIM settings and fixed initial-noise batches. "
        "This rules out the measured loader/sampler path as the source of P17's FID difference for these fixed probes; it does not prove all FID code paths are identical."
        if records["status"] == "PASS" else
        "A reproducible difference exists in the fixed P11/P17 loader probe; inspect the recorded scheduler, forward, and PNG deltas. No FID was rerun."
    )
    records["hard_limits"] = {"FID_calls": 0, "generated_batches": 4, "generated_sample_count": 64, "files_written_outside_P18": False}
    p.write_json(p.OUT / "evidence/evaluator_probe.json", records)
    p.write_json(p.OUT / "evidence/fixed_noise_probe.json", {
        "P11_original_loader": records["P11_original_loader"]["two_batch_noise_and_pngs"],
        "P17_wrapper": records["P17_wrapper"]["two_batch_noise_and_pngs"],
        "comparison": records["scheduler_comparison"],
    })
    print(f"evaluation_probe_status={records['status']}")


if __name__ == "__main__":
    main()
