#!/usr/bin/env python3
"""Apply DeMe's fixed TaskVector merge code and verify it before sampling."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = ROOT / "deliverables" / "DEME_REAL_EXPERIMENT_20261022"
FIXED_SOURCE = ROOT / "deliverables" / "P06_20261020_01" / "source" / "patched"
MODEL_DIR = EXPERIMENT_DIR / "assets" / "model" / "google-ddpm-cifar10-32-267b167"
BRANCH_DIRS = EXPERIMENT_DIR / "runs" / "branches"
OUTPUT_DIR = EXPERIMENT_DIR / "runs" / "deme_merge_short"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_branch_results() -> list[tuple[int, Path, dict]]:
    chosen = []
    for branch in range(4):
        if branch == 0:
            candidates = sorted((EXPERIMENT_DIR / "runs").glob("smoke_attempt_0*/smoke_result.json"))
        else:
            candidates = sorted(BRANCH_DIRS.glob(f"branch_0{branch}-attempt_0*/branch_result.json"))
        result = None
        result_path = None
        for path in candidates:
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            checkpoint = Path(item.get("checkpoint", ""))
            if item.get("status") == "completed" and checkpoint.is_file():
                result, result_path = item, path
                break
        if result is None:
            raise FileNotFoundError(f"No successful 5-update checkpoint recorded for branch {branch}")
        chosen.append((branch, result_path, result))
    return chosen


def main() -> None:
    global OUTPUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=float, nargs=4, default=[0.25, 0.25, 0.25, 0.25])
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    OUTPUT_DIR = args.output_dir.resolve()
    weights = np.asarray(args.weights, dtype=np.float64)
    if not np.isfinite(weights).all():
        raise ValueError("All merge weights must be finite")
    if args.samples < 1 or args.ddim_steps < 1:
        raise ValueError("samples and ddim-steps must be positive")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Run this bounded merge/sample check with exactly one CUDA-visible device")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite merge output: {OUTPUT_DIR}")
    if not (MODEL_DIR / "model_index.json").is_file():
        raise FileNotFoundError(MODEL_DIR)

    sys.path.insert(0, str(FIXED_SOURCE))
    from diffusers import DDIMPipeline, DDIMScheduler
    from diffusers import DDPMPipeline
    from merge import learn_addition

    branch_results = find_branch_results()
    checkpoints = [str(Path(item[2]["checkpoint"]).resolve()) for item in branch_results]
    OUTPUT_DIR.mkdir(parents=True)
    merged_dir = OUTPUT_DIR / "fixed_merge_output"
    # This calls the preserved DeMe implementation: theta_0 + sum_i w_i(theta_i - theta_0).
    learn_addition(
        str(MODEL_DIR),
        checkpoints,
        output_dir=str(merged_dir),
        weights=tuple(float(x) for x in weights),
    )
    merged_object_path = merged_dir / "diffusion_pytorch_model.bin"
    merged_model = torch.load(str(merged_object_path), map_location="cpu")
    if not isinstance(merged_model, torch.nn.Module):
        raise TypeError("Fixed DeMe merge output is not a serialized UNet module")
    merged_state = merged_model.state_dict()

    base_pipeline = DDIMPipeline.from_pretrained(str(MODEL_DIR))
    origin_model = base_pipeline.unet
    origin_model.add_adapters()
    base_state = origin_model.state_dict()
    if set(base_state) != set(merged_state):
        raise ValueError("Merged model parameter keys differ from the adapted base model")
    branch_states = [torch.load(path, map_location="cpu") for path in checkpoints]
    if any(not isinstance(state, dict) for state in branch_states):
        raise TypeError("Expected state dictionaries in all four branch checkpoints")
    for index, state in enumerate(branch_states):
        if set(state) != set(base_state):
            raise ValueError(f"Branch {index} parameter key set differs from the adapted base model")

    max_abs_error = 0.0
    branch_delta_norms = []
    nonzero_delta_tensors = []
    for index, state in enumerate(branch_states):
        squared_norm = 0.0
        nonzero = 0
        for key, base_value in base_state.items():
            value = state[key]
            if value.shape != base_value.shape or value.dtype != base_value.dtype:
                raise ValueError(f"Branch {index} shape/dtype mismatch at {key}")
            if base_value.dtype in (torch.int64, torch.uint8):
                continue
            delta = value - base_value
            squared_norm += float(torch.sum(delta.float() ** 2).item())
            if torch.count_nonzero(delta).item():
                nonzero += 1
        branch_delta_norms.append(math.sqrt(squared_norm))
        nonzero_delta_tensors.append(nonzero)
    if any(count == 0 for count in nonzero_delta_tensors):
        raise ValueError(f"At least one branch has no parameter change: {nonzero_delta_tensors}")

    for key, base_value in base_state.items():
        if base_value.dtype in (torch.int64, torch.uint8):
            expected = base_value
        else:
            expected = base_value.clone()
            for weight, state in zip(weights, branch_states):
                expected.add_((state[key] - base_value) * float(weight))
        observed = merged_state[key]
        if base_value.dtype in (torch.int64, torch.uint8):
            if not torch.equal(expected, observed):
                raise ValueError(f"Integer/buffer value changed unexpectedly at {key}")
        else:
            error = float((expected - observed).abs().max().item())
            max_abs_error = max(max_abs_error, error)
            if not torch.allclose(expected, observed, rtol=1e-5, atol=1e-7):
                raise ValueError(f"Merged task-vector formula mismatch at {key}: max abs error {error}")

    scheduler_config = base_pipeline.scheduler.config
    del base_pipeline, origin_model, base_state, branch_states
    sample_pipeline = DDIMPipeline(
        unet=merged_model,
        scheduler=DDIMScheduler.from_config(scheduler_config),
    ).to("cuda:0")
    generator = torch.Generator(device="cuda:0").manual_seed(20261022)
    output = sample_pipeline(
        batch_size=args.samples,
        num_inference_steps=args.ddim_steps,
        generator=generator,
        output_type="pil",
    )
    images = output.images
    if len(images) != args.samples:
        raise ValueError(f"Expected {args.samples} images, got {len(images)}")
    for index, image in enumerate(images):
        if image.size != (32, 32) or image.mode != "RGB":
            raise ValueError(f"Sample {index} has invalid size/mode {image.size}/{image.mode}")
        image.save(OUTPUT_DIR / f"sample_{index:02d}.png")
    columns = min(4, args.samples)
    rows = (args.samples + columns - 1) // columns
    grid = Image.new("RGB", (columns * 32, rows * 32), color=(255, 255, 255))
    for index, image in enumerate(images):
        grid.paste(image, ((index % columns) * 32, (index // columns) * 32))
    grid.save(OUTPUT_DIR / "samples_grid.png")

    result = {
        "status": "completed",
        "method": "preserved DeMe TaskVector.learn_addition",
        "formula": "theta_0 + sum_i w_i * (theta_i - theta_0)",
        "weights": weights.tolist(),
        "weights_are_paper_grid_search_optimum": False,
        "note": "Equal coefficients used for a bounded mechanism check; no quality claim or coefficient search.",
        "branch_results": [
            {
                "branch": index,
                "result_file": str(result_path.resolve()),
                "checkpoint": checkpoints[index],
                "checkpoint_sha256": sha256(Path(checkpoints[index])),
                "task_vector_l2_norm": branch_delta_norms[index],
                "changed_tensor_count": nonzero_delta_tensors[index],
            }
            for index, result_path, _ in branch_results
        ],
        "merged_object": str(merged_object_path.resolve()),
        "merged_object_sha256": sha256(merged_object_path),
        "formula_validation_max_abs_error": max_abs_error,
        "inference": {
            "scheduler": "DDIM",
            "steps": args.ddim_steps,
            "samples": args.samples,
            "seed": 20261022,
            "grid": str((OUTPUT_DIR / "samples_grid.png").resolve()),
        },
    }
    (OUTPUT_DIR / "merge_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
