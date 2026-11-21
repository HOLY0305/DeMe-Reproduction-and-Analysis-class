#!/usr/bin/env python3
"""Fixed-input CIFAR-10 test-set epsilon diagnostic; inference only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import p18_common as p
import torch
from diffusers import DDPMScheduler
from PIL import Image


IMAGE_COUNT = 1024
BATCH = 16
BINS = ((0, 250), (250, 500), (500, 750), (750, 1000))
INPUT_SEED = 2026111901
BOOTSTRAP_SEED = 2026111902
BOOTSTRAP_N = 1000


def load_fixed_test_images():
    manifest_path = p.TEST_DIR / "dataset_manifest.json"
    manifest = p.read_json(manifest_path)
    paths = sorted(p.TEST_DIR.glob("image_*.png"), key=lambda item: item.name)
    if manifest.get("split") != "test" or manifest.get("images") != 10000 or len(paths) != 10000:
        raise RuntimeError("CIFAR-10 held-out test cache identity/count does not match its manifest")
    expected = [f"image_{i:05d}.png" for i in range(IMAGE_COUNT)]
    if [x.name for x in paths[:IMAGE_COUNT]] != expected:
        raise RuntimeError("CIFAR-10 test cache does not expose the preregistered stable lexicographic order")
    pixels = np.empty((IMAGE_COUNT, 3, 32, 32), dtype=np.uint8)
    records = []
    selected_hash = hashlib.sha256()
    for index, path in enumerate(paths[:IMAGE_COUNT]):
        file_hash = p.sha256_file(path)
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if rgb.size != (32, 32):
                raise RuntimeError(f"Unexpected CIFAR-10 test image shape: {path} {rgb.size}")
            pixels[index] = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)
        records.append({"index": index, "name": path.name, "sha256": file_hash})
        selected_hash.update(path.name.encode("ascii") + b"\0" + bytes.fromhex(file_hash))
    return torch.from_numpy(pixels), {
        "path": str(p.TEST_DIR.resolve()), "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": p.sha256_file(manifest_path), "manifest": manifest,
        "selection_rule": "lexicographically sorted image_*.png, indices 0..1023",
        "image_count": IMAGE_COUNT, "selected_files_sha256": selected_hash.hexdigest(),
        "selected_file_records": records,
    }


def build_events():
    x0_u8, dataset_record = load_fixed_test_images()
    x0 = x0_u8.to(torch.float32).div_(255.0).sub_(0.5).div_(0.5)
    gen = torch.Generator(device="cpu").manual_seed(INPUT_SEED)
    event_data = []
    for bin_index, (low, high) in enumerate(BINS):
        # Predeclared deterministic draw order: all t for this bin, then its epsilon tensor.
        t = torch.randint(low, high, (IMAGE_COUNT,), generator=gen, dtype=torch.long)
        epsilon = torch.randn((IMAGE_COUNT, 3, 32, 32), generator=gen, dtype=torch.float32)
        event_data.append({"bin_index": bin_index, "range": [low, high], "timesteps": t, "epsilon": epsilon})
    return x0_u8, x0, dataset_record, event_data


def event_batch_hash(bin_index, start, names, t, epsilon, x_t):
    digest = hashlib.sha256()
    digest.update(b"P18_CIFAR10_TEST_EVENT_V1\0")
    digest.update(np.asarray([bin_index, start, start + len(names)], dtype=np.int64).tobytes())
    for name in names:
        digest.update(name.encode("ascii") + b"\0")
    digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    digest.update(epsilon.detach().cpu().contiguous().numpy().tobytes())
    digest.update(x_t.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate_model(name, checkpoint, x0, dataset_record, event_data, scheduler, p11_predictions=None, expected_batch_hashes=None):
    if p.sha256_file(checkpoint) != p.EXPECTED_MODEL_SHA[name]:
        raise RuntimeError(f"{name} checkpoint SHA mismatch before fixed test inference")
    model = torch.load(checkpoint, map_location="cpu")
    model.eval().to("cuda:0")
    if any(param.requires_grad for param in model.parameters()):
        # Loading the serialized Module can preserve its training flags; inference mode remains strictly read-only.
        model.requires_grad_(False)
    per_sample_mse = np.zeros((4, IMAGE_COUNT), dtype=np.float64)
    pred_mean = np.zeros(4, dtype=np.float64)
    pred_rms = np.zeros(4, dtype=np.float64)
    pred_diff_rms = np.zeros(4, dtype=np.float64)
    pred_cosine = np.zeros(4, dtype=np.float64)
    batch_hashes = []
    retained_predictions = [] if name == "P11" else None
    p11_image_names = [row["name"] for row in dataset_record["selected_file_records"]]
    with torch.inference_mode():
        for bin_row in event_data:
            bin_index = bin_row["bin_index"]
            t_all, eps_all = bin_row["timesteps"], bin_row["epsilon"]
            bin_preds = []
            bin_diff_square_sum = 0.0
            bin_cosine_sum = 0.0
            for start in range(0, IMAGE_COUNT, BATCH):
                end = start + BATCH
                clean = x0[start:end].to("cuda:0")
                timesteps = t_all[start:end].to("cuda:0")
                epsilon = eps_all[start:end].to("cuda:0")
                noisy = scheduler.add_noise(clean, epsilon, timesteps)
                names = p11_image_names[start:end]
                event_hash = event_batch_hash(bin_index, start, names, t_all[start:end], eps_all[start:end], noisy)
                batch_hashes.append(event_hash)
                pred = p.extract_epsilon(model(noisy, timesteps)).float()
                if pred.shape != epsilon.shape or not torch.isfinite(pred).all():
                    raise RuntimeError(f"{name} invalid fixed test output at bin={bin_index}, start={start}")
                per_sample_mse[bin_index, start:end] = (pred - epsilon).square().flatten(1).mean(1).cpu().numpy()
                pred_mean[bin_index] += float(pred.sum().cpu())
                pred_rms[bin_index] += float(pred.square().sum().cpu())
                if name == "P11":
                    bin_preds.append(pred.cpu())
                else:
                    reference = p11_predictions[bin_index][start:end].to(pred.device)
                    difference = pred - reference
                    bin_diff_square_sum += float(difference.square().sum().cpu())
                    lhs = pred.flatten(1)
                    rhs = reference.flatten(1)
                    cosine = torch.nn.functional.cosine_similarity(lhs, rhs, dim=1, eps=1e-12)
                    bin_cosine_sum += float(cosine.sum().cpu())
            pred_mean[bin_index] /= IMAGE_COUNT * 3 * 32 * 32
            pred_rms[bin_index] = (pred_rms[bin_index] / (IMAGE_COUNT * 3 * 32 * 32)) ** 0.5
            if name == "P11":
                retained_predictions.append(torch.cat(bin_preds, dim=0))
            else:
                pred_diff_rms[bin_index] = (bin_diff_square_sum / (IMAGE_COUNT * 3 * 32 * 32)) ** 0.5
                pred_cosine[bin_index] = bin_cosine_sum / IMAGE_COUNT
            print(f"{name}: bin={bin_index} range=[{bin_row['range'][0]},{bin_row['range'][1]}) mean_mse={per_sample_mse[bin_index].mean():.8f}", flush=True)
    model_digest_before_release = p.c.state_digest(model)
    del model
    torch.cuda.empty_cache()
    return {
        "per_sample_mse": per_sample_mse,
        "pred_mean": pred_mean, "pred_rms": pred_rms,
        "pred_diff_rms_vs_P11": pred_diff_rms, "pred_cosine_vs_P11": pred_cosine,
        "predictions": retained_predictions,
        "event_batch_hashes": batch_hashes,
        "event_hash_aggregate_sha256": hashlib.sha256(b"".join(bytes.fromhex(x) for x in batch_hashes)).hexdigest(),
        "state_values_sha256_after_inference": model_digest_before_release,
    }


def bootstrap_differences(mse, model_a, model_b, indices, bin_index=None):
    delta = mse[model_a] - mse[model_b]
    if bin_index is not None:
        values = delta[bin_index]
    else:
        values = delta.mean(axis=0)
    draws = values[indices].mean(axis=1)
    return {"mean_difference": float(values.mean()), "ci95_low": float(np.quantile(draws, 0.025)),
            "ci95_high": float(np.quantile(draws, 0.975)), "bootstrap_resamples": int(indices.shape[0]),
            "cluster_unit": "image index; all four bins resampled together" if bin_index is None else "image index within fixed bin"}


def main():
    gpu_before = p.require_authorized_gpu(4000)
    x0_u8, x0, dataset_record, event_data = build_events()
    scheduler = DDPMScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                              beta_schedule="linear", prediction_type="epsilon")
    results = {}
    p11_result = evaluate_model("P11", p.MODEL_PATHS["P11"], x0, dataset_record, event_data, scheduler)
    results["P11"] = p11_result
    p11_predictions = p11_result["predictions"]
    for name in ("A", "B"):
        results[name] = evaluate_model(name, p.MODEL_PATHS[name], x0, dataset_record, event_data, scheduler,
                                       p11_predictions=p11_predictions)
    input_hash_match = all(results[name]["event_batch_hashes"] == results["P11"]["event_batch_hashes"] for name in ("A", "B"))
    if not input_hash_match:
        raise RuntimeError("Fixed x_t,t,epsilon event hashes differ between models")

    mse = {name: results[name]["per_sample_mse"] for name in ("P11", "A", "B")}
    bootstrap_rng = torch.Generator(device="cpu").manual_seed(BOOTSTRAP_SEED)
    bootstrap_indices = torch.randint(0, IMAGE_COUNT, (BOOTSTRAP_N, IMAGE_COUNT), generator=bootstrap_rng, dtype=torch.long).numpy()
    per_bin_bootstrap = {
        (left, right): [bootstrap_differences(mse, left, right, bootstrap_indices, bin_index=i) for i in range(4)]
        for left, right in (("A", "P11"), ("B", "P11"), ("B", "A"))
    }
    overall_bootstrap = {
        f"{left}_minus_{right}": bootstrap_differences(mse, left, right, bootstrap_indices)
        for left, right in (("A", "P11"), ("B", "P11"), ("B", "A"))
    }

    csv_rows = []
    for bin_index, (low, high) in enumerate(BINS):
        for name in ("P11", "A", "B"):
            values = mse[name][bin_index]
            row = {
                "model": name, "bin_index": bin_index, "timestep_low": low, "timestep_high_exclusive": high,
                "sample_count": IMAGE_COUNT, "mean_epsilon_mse": float(values.mean()),
                "median_per_sample_epsilon_mse": float(np.median(values)), "p90_per_sample_epsilon_mse": float(np.quantile(values, 0.90)),
                "epsilon_prediction_mean": float(results[name]["pred_mean"][bin_index]),
                "epsilon_prediction_rms": float(results[name]["pred_rms"][bin_index]),
                "prediction_diff_rms_vs_P11": 0.0 if name == "P11" else float(results[name]["pred_diff_rms_vs_P11"][bin_index]),
                "prediction_cosine_vs_P11": 1.0 if name == "P11" else float(results[name]["pred_cosine_vs_P11"][bin_index]),
                "mse_delta_vs_P11": float(values.mean() - mse["P11"][bin_index].mean()),
                "mse_percent_vs_P11": float((values.mean() / mse["P11"][bin_index].mean() - 1.0) * 100.0),
                "mse_delta_vs_A": float(values.mean() - mse["A"][bin_index].mean()),
            }
            csv_rows.append(row)

    import csv
    csv_path = p.OUT / "data/heldout_bin_mse.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    global_mse = {name: float(mse[name].mean(axis=0).mean()) for name in ("P11", "A", "B")}
    probe = {
        "status": "PASS", "dataset": dataset_record,
        "input_seed": INPUT_SEED, "input_draw_order": "for each bin in order: 1024 CPU timesteps then 1024x3x32x32 CPU epsilon, shared CPU generator",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_N,
        "input_event_count": 4096, "input_event_batch_count": len(results["P11"]["event_batch_hashes"]),
        "input_event_batch_hashes": results["P11"]["event_batch_hashes"],
        "input_event_aggregate_sha256": results["P11"]["event_hash_aggregate_sha256"],
        "all_models_used_exact_same_xt_t_epsilon_hashes": input_hash_match,
        "diffusion_scheduler": {"num_train_timesteps": 1000, "beta_start": 0.0001, "beta_end": 0.02,
                                "beta_schedule": "linear", "prediction_type": "epsilon"},
        "batch_size": BATCH, "mode": "eval", "grad_enabled": False,
        "global_equal_bin_weight_epsilon_mse": global_mse,
        "global_deltas": {f"{left}_minus_{right}": global_mse[left] - global_mse[right]
                          for left, right in (("A", "P11"), ("B", "P11"), ("B", "A"))},
        "paired_cluster_bootstrap_95pct": {"per_bin": {f"{a}_minus_{b}": per_bin_bootstrap[(a, b)] for a, b in (("A", "P11"), ("B", "P11"), ("B", "A"))},
                                            "equal_bin_global": overall_bootstrap},
        "models": {name: {
            "checkpoint_sha256": p.sha256_file(p.MODEL_PATHS[name]),
            "state_values_sha256_after_inference": results[name]["state_values_sha256_after_inference"],
            "state_not_modified_by_inference": results[name]["state_values_sha256_after_inference"] == p.c.state_digest(torch.load(p.MODEL_PATHS[name], map_location="cpu")),
            "per_bin_mean_epsilon_mse": [float(mse[name][i].mean()) for i in range(4)],
            "per_bin_median_epsilon_mse": [float(np.median(mse[name][i])) for i in range(4)],
            "per_bin_p90_epsilon_mse": [float(np.quantile(mse[name][i], 0.90)) for i in range(4)],
            "per_bin_epsilon_prediction_mean": results[name]["pred_mean"].tolist(),
            "per_bin_epsilon_prediction_rms": results[name]["pred_rms"].tolist(),
            "per_bin_prediction_diff_rms_vs_P11": results[name]["pred_diff_rms_vs_P11"].tolist(),
            "per_bin_prediction_cosine_vs_P11": results[name]["pred_cosine_vs_P11"].tolist(),
        } for name in ("P11", "A", "B")},
        "measurement_boundary": "Single-step epsilon MSE is not FID; bootstrap intervals describe only paired diagnostic inputs, not training-seed variation.",
        "gpu_before": gpu_before, "gpu_after": p.authorized_gpu_status(),
        "no_training_or_fid": True,
    }
    p.write_json(p.OUT / "evidence/heldout_probe.json", probe)
    print("heldout_probe_status=PASS")
    print(json.dumps({"global_equal_bin_weight_epsilon_mse": global_mse, "global_deltas": probe["global_deltas"]}, indent=2))


if __name__ == "__main__":
    main()
