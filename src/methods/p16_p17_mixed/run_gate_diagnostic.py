#!/usr/bin/env python3
"""P16 asset identity audit and preregistered timestep expert gate."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/raid/huanghonglin/workspace/Generative")
P16 = ROOT / "deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P15 = ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
EXPERIMENT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
BASE = P10 / "assets/ema_converted_base"
STUDENT = P11 / "runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
MERGE_REGISTRY = P11 / "runs/merge_models/merge_registry.json"
TEST_DIR = EXPERIMENT / "assets/cifar10/cifar10_imagefolder_test"
RUNS_GATE = P16 / "runs/gate"
DATA_OUT = P16 / "验收/data"
RANGES = ((0, 250), (250, 500), (500, 750), (750, 1000))
BIN_NAMES = ("B0", "B1", "B2", "B3")
EXPECTED_STUDENT_SHA = "49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2"
EXPECTED_BASE_SHA = "7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9"
EXPECTED_TEACHER_SHAS = (
    "80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5",
    "ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d",
    "5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e",
    "2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5",
)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED))

import numpy as np
import torch
from diffusers import DDPMPipeline, DDPMScheduler
from PIL import Image
from torchvision import transforms


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def sha256_tensor(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def gpu_status() -> dict:
    values = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID, "--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {
        "uuid": values[0].strip(),
        "name": values[1].strip(),
        "memory_used_mib": int(values[2]),
        "memory_free_mib": int(values[3]),
        "utilization_percent": int(values[4]),
    }


def wait_for_gpu(min_free_mib: int = 4000) -> dict:
    while True:
        status = gpu_status()
        if status["memory_free_mib"] >= min_free_mib:
            return status
        print(f"waiting for shared GPU memory: free={status['memory_free_mib']} MiB; shared processes untouched", flush=True)
        time.sleep(30)


def finite_number(value: float):
    result = float(value)
    return result if np.isfinite(result) else None


def model_schema(model: torch.nn.Module) -> list[dict]:
    return [
        {"key": key, "shape": list(value.shape), "dtype": str(value.dtype)}
        for key, value in sorted(model.state_dict().items())
    ]


def checkpoint_meta(path: Path, expected_sha: str | None = None) -> dict:
    digest = sha256_file(path)
    if expected_sha and digest != expected_sha:
        raise RuntimeError(f"SHA256 mismatch: {path}: {digest} != {expected_sha}")
    return {"path": str(path.resolve()), "sha256": digest, "size_bytes": path.stat().st_size}


def load_teacher(bin_index: int):
    branch = P10_RUN / f"branch_{bin_index:02d}"
    status_path = branch / "status.txt"
    command_path = branch / "command.txt"
    checkpoint = branch / "output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
    status = status_path.read_text(encoding="utf-8").strip()
    if not status.startswith("COMPLETE updates=20000 "):
        raise RuntimeError(f"P10 branch {bin_index} status is not a final 20K completion: {status}")
    match = re.search(r"checkpoint_sha256=([0-9a-f]{64})", status)
    if not match:
        raise RuntimeError(f"P10 branch {bin_index} has no checkpoint SHA in status.txt")
    meta = checkpoint_meta(checkpoint, EXPECTED_TEACHER_SHAS[bin_index])
    if match.group(1) != meta["sha256"]:
        raise RuntimeError(f"P10 branch {bin_index} status/checkpoint SHA mismatch")
    command = command_path.read_text(encoding="utf-8")
    low, high = RANGES[bin_index]
    required_tokens = (
        "--num_iters 20000",
        "--use_ema",
        "--add_lora_layer",
        "--full_unet_finetune",
        f"--kd_low {low}",
        f"--kd_high {high}",
        f"--model_config_name_or_path {BASE}",
    )
    missing = [token for token in required_tokens if token not in command]
    if missing:
        raise RuntimeError(f"P10 branch {bin_index} command does not prove expected identity: {missing}")
    model = DDPMPipeline.from_pretrained(str(BASE), local_files_only=True).unet
    if model.adapter_list is not None:
        raise RuntimeError("fresh P10 base unexpectedly has adapters already inserted")
    model.add_adapters()
    stored = torch.load(checkpoint, map_location="cpu")
    if isinstance(stored, torch.nn.Module):
        stored = stored.state_dict()
    target = model.state_dict()
    if set(stored) != set(target):
        raise RuntimeError(
            f"P10 branch {bin_index} key mismatch: missing={sorted(set(target)-set(stored))[:8]}, "
            f"unexpected={sorted(set(stored)-set(target))[:8]}"
        )
    schema_checks = []
    for key in sorted(target):
        source_value = stored[key]
        target_value = target[key]
        if tuple(source_value.shape) != tuple(target_value.shape) or source_value.dtype != target_value.dtype:
            raise RuntimeError(
                f"P10 branch {bin_index} shape/dtype mismatch for {key}: "
                f"{tuple(source_value.shape)}/{source_value.dtype} != "
                f"{tuple(target_value.shape)}/{target_value.dtype}"
            )
        schema_checks.append({"key": key, "shape": list(source_value.shape), "dtype": str(source_value.dtype)})
    loaded = model.load_state_dict(stored, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"P10 branch {bin_index} strict load returned {loaded}")
    model.requires_grad_(False)
    model.eval()
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError(f"P10 branch {bin_index} was not frozen/eval after load")
    if len(model.adapter_list) != 9:
        raise RuntimeError(f"P10 branch {bin_index} does not have exactly nine Projection layers")
    value_digest = state_digest(model)
    return model, {
        "branch": f"B{bin_index}",
        "timestep_range": [low, high],
        "status_path": str(status_path.resolve()),
        "status": status,
        "command_path": str(command_path.resolve()),
        "command_sha256": sha256_file(command_path),
        "checkpoint": meta,
        "state_dict_load": "strict=True",
        "loaded_tensor_count": len(schema_checks),
        "state_schema_sha256": sha256_json(schema_checks),
        "state_values_sha256": value_digest,
        "state_schema": schema_checks,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "projection_count": len(model.adapter_list),
        "eval": not model.training,
        "all_parameters_frozen": all(not parameter.requires_grad for parameter in model.parameters()),
    }


def fixed_gate_inputs():
    image_paths = sorted(TEST_DIR.glob("image_*.png"))
    if len(image_paths) != 10_000:
        raise RuntimeError(f"Expected exactly 10,000 local CIFAR-10 test images, got {len(image_paths)}")
    expected_names = [f"image_{index:05d}.png" for index in range(10_000)]
    if [path.name for path in image_paths] != expected_names:
        raise RuntimeError("CIFAR-10 test image names/order do not match the indexed P10 imagefolder asset")
    index_generator = torch.Generator(device="cpu").manual_seed(20261118)
    indices = torch.randperm(10_000, generator=index_generator)[:512]
    timestep_generator = torch.Generator(device="cpu").manual_seed(20261119)
    clean_timesteps = torch.cat(
        [torch.randint(low, high, (128,), generator=timestep_generator, dtype=torch.long) for low, high in RANGES]
    )
    image_transform = transforms.Compose(
        [
            transforms.Resize(32, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomCrop(32),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    clean_images = []
    image_records = []
    for index_tensor in indices:
        index = int(index_tensor)
        path = image_paths[index]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if rgb.size != (32, 32):
                raise RuntimeError(f"Unexpected P10 test image size at {path}: {rgb.size}")
            clean_images.append(image_transform(rgb))
        image_records.append({"index": index, "filename": path.name, "sha256": sha256_file(path)})
    x0 = torch.stack(clean_images).to(dtype=torch.float32)
    noise_generator = torch.Generator(device="cpu").manual_seed(20261120)
    noise = torch.randn((1024, 3, 32, 32), generator=noise_generator, dtype=torch.float32)
    x0_repeated = x0.repeat_interleave(2, dim=0)
    t_repeated = clean_timesteps.repeat_interleave(2)
    image_indices_repeated = indices.repeat_interleave(2)
    repeats = torch.tensor([0, 1], dtype=torch.long).repeat(512)
    return {
        "indices": indices,
        "clean_timesteps": clean_timesteps,
        "x0": x0_repeated,
        "timesteps": t_repeated,
        "noise": noise,
        "image_indices": image_indices_repeated,
        "repeat_ids": repeats,
        "image_records": image_records,
        "index_sha256": sha256_tensor(indices),
        "timestep_sha256": sha256_tensor(clean_timesteps),
        "noise_sha256": sha256_tensor(noise),
    }


def forward_sample(model: torch.nn.Module, x: torch.Tensor, t: torch.Tensor, label: str) -> torch.Tensor:
    output = model(x, t)
    prediction = output.sample if hasattr(output, "sample") else output[0] if isinstance(output, tuple) else None
    if not isinstance(prediction, torch.Tensor):
        raise RuntimeError(f"{label} forward did not return a tensor epsilon prediction")
    if prediction.shape != x.shape:
        raise RuntimeError(f"{label} output shape {tuple(prediction.shape)} != input shape {tuple(x.shape)}")
    if not torch.isfinite(prediction).all():
        raise RuntimeError(f"{label} output contains non-finite values")
    return prediction.float()


def evaluate_gate(inputs: dict, student: torch.nn.Module, teacher_audits: list[dict], gpu_before: dict) -> tuple[dict, dict, dict]:
    device = torch.device("cuda:0")
    scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", prediction_type="epsilon")
    alpha = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    x0 = inputs["x0"].to(device)
    noise = inputs["noise"].to(device)
    timesteps = inputs["timesteps"].to(device)
    xt = scheduler.add_noise(x0, noise, timesteps)
    if xt.shape != (1024, 3, 32, 32) or not torch.isfinite(xt).all():
        raise RuntimeError("q_sample output failed shape/finite validation")
    student.eval()
    student.requires_grad_(False)
    student = student.to(device)
    student_before = state_digest(student)
    probe_student_a = torch.load(STUDENT, map_location="cpu").eval().requires_grad_(False).to(device)
    probe_student_b = torch.load(STUDENT, map_location="cpu").eval().requires_grad_(False).to(device)
    if len(probe_student_a.adapter_list) != 9 or len(probe_student_b.adapter_list) != 9:
        raise RuntimeError("P11 Student checkpoint is missing one or more Projection layers")
    with torch.no_grad():
        probe_x = xt[:4]
        probe_t = timesteps[:4]
        probe_a = forward_sample(probe_student_a, probe_x, probe_t, "P11 Student reload A")
        probe_b = forward_sample(probe_student_b, probe_x, probe_t, "P11 Student reload B")
        if not torch.equal(probe_a, probe_b):
            raise RuntimeError("Independent P11 checkpoint reloads are not elementwise forward-identical")
    student_schema = model_schema(student)
    student_meta = {
        "checkpoint": checkpoint_meta(STUDENT, EXPECTED_STUDENT_SHA),
        "p11_registry_path": str(MERGE_REGISTRY.resolve()),
        "p11_registry_sha256": sha256_file(MERGE_REGISTRY),
        "merge_weights": [0.125, 0.125, 0.125, 0.125],
        "teacher_source_branches": [audit["checkpoint"]["sha256"] for audit in teacher_audits],
        "independent_reload_forward_elementwise_equal": True,
        "forward_probe_shape": list(probe_a.shape),
        "forward_probe_timestep": probe_t[:].detach().cpu().tolist(),
        "forward_probe_output_sha256": sha256_tensor(probe_a),
        "parameter_count": sum(parameter.numel() for parameter in student.parameters()),
        "trainable_parameter_count_before_gate_freeze": sum(parameter.numel() for parameter in torch.load(STUDENT, map_location="cpu").parameters() if parameter.requires_grad),
        "projection_count": len(student.adapter_list),
        "state_tensor_count": len(student_schema),
        "state_schema_sha256": sha256_json(student_schema),
        "state_schema": student_schema,
        "model_class": f"{student.__class__.__module__}.{student.__class__.__name__}",
        "forward_output_semantics": "sample epsilon; P11/P10 prediction_type=epsilon; output shape [B,3,32,32]",
    }
    del probe_student_a, probe_student_b, probe_a, probe_b
    torch.cuda.empty_cache()

    all_rows = []
    bins = []
    image_indices_cpu = inputs["image_indices"]
    repeats_cpu = inputs["repeat_ids"]
    for bin_index, (low, high) in enumerate(RANGES):
        sample_positions = torch.nonzero(
            (inputs["timesteps"] >= low) & (inputs["timesteps"] < high), as_tuple=False
        ).flatten()
        if sample_positions.numel() != 256:
            raise RuntimeError(f"Bin B{bin_index} has {sample_positions.numel()} noise samples, expected 256")
        teacher_path = (
            P10_RUN / f"branch_{bin_index:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        )
        teacher_state_before = teacher_audits[bin_index]["state_values_sha256"]
        teacher = load_teacher(bin_index)[0].to(device)
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError(f"Teacher B{bin_index} is not frozen/eval immediately before forward")
        rows = []
        student_pixel_losses = []
        teacher_pixel_losses = []
        disagreement_pixel_losses = []
        with torch.no_grad():
            for first in range(0, 256, 16):
                positions = sample_positions[first : first + 16].to(device)
                input_batch = xt[positions]
                timestep_batch = timesteps[positions]
                noise_batch = noise[positions]
                student_prediction = forward_sample(student, input_batch, timestep_batch, f"Student B{bin_index}")
                teacher_prediction = forward_sample(teacher, input_batch, timestep_batch, f"Teacher B{bin_index}")
                student_losses = (student_prediction - noise_batch).square().mean(dim=(1, 2, 3))
                teacher_losses = (teacher_prediction - noise_batch).square().mean(dim=(1, 2, 3))
                disagreement = (student_prediction - teacher_prediction).square().mean(dim=(1, 2, 3))
                if not (torch.isfinite(student_losses).all() and torch.isfinite(teacher_losses).all() and torch.isfinite(disagreement).all()):
                    raise RuntimeError(f"Non-finite diagnostic result in bin B{bin_index}")
                student_pixel_losses.extend(student_losses.cpu().tolist())
                teacher_pixel_losses.extend(teacher_losses.cpu().tolist())
                disagreement_pixel_losses.extend(disagreement.cpu().tolist())
                for local_index in range(len(positions)):
                    original_position = int(positions[local_index].item())
                    rows.append({
                        "sample_position": original_position,
                        "image_index": int(image_indices_cpu[original_position]),
                        "noise_repeat": int(repeats_cpu[original_position]),
                        "timestep": int(timestep_batch[local_index].item()),
                        "student_epsilon_mse": finite_number(student_losses[local_index].item()),
                        "expert_epsilon_mse": finite_number(teacher_losses[local_index].item()),
                        "student_expert_disagreement_mse": finite_number(disagreement[local_index].item()),
                    })
        teacher.requires_grad_(False)
        grad_none = all(parameter.grad is None for parameter in teacher.parameters())
        teacher_after = state_digest(teacher)
        del teacher
        torch.cuda.empty_cache()
        if not grad_none:
            raise RuntimeError(f"Teacher B{bin_index} accumulated gradients")
        if teacher_after != teacher_state_before:
            raise RuntimeError(f"Teacher B{bin_index} state changed during no-grad forward")
        student_mse = float(np.mean(student_pixel_losses, dtype=np.float64))
        expert_mse = float(np.mean(teacher_pixel_losses, dtype=np.float64))
        disagreement_mse = float(np.mean(disagreement_pixel_losses, dtype=np.float64))
        relative_gain = (student_mse - expert_mse) / student_mse if student_mse > 0 else float("nan")
        finite = bool(
            len(rows) == 256
            and np.isfinite(student_mse)
            and np.isfinite(expert_mse)
            and np.isfinite(disagreement_mse)
            and np.isfinite(relative_gain)
            and all(
                row[key] is not None
                for row in rows
                for key in ("student_epsilon_mse", "expert_epsilon_mse", "student_expert_disagreement_mse")
            )
        )
        active = bool(relative_gain >= 0.01 and disagreement_mse > 1e-10) if finite else False
        bin_record = {
            "bin": BIN_NAMES[bin_index],
            "timestep_range": [low, high],
            "unique_images": 128,
            "noise_samples": len(rows),
            "timestep_min": int(min(row["timestep"] for row in rows)),
            "timestep_max": int(max(row["timestep"] for row in rows)),
            "timestep_values_by_image": inputs["clean_timesteps"][bin_index * 128 : (bin_index + 1) * 128].tolist(),
            "student_epsilon_mse": finite_number(student_mse),
            "expert_epsilon_mse": finite_number(expert_mse),
            "relative_gain": finite_number(relative_gain),
            "student_expert_disagreement_mse": finite_number(disagreement_mse),
            "all_metrics_finite": finite,
            "teacher_requires_grad_false": True,
            "teacher_eval": True,
            "teacher_gradients_all_none": grad_none,
            "teacher_state_digest_before_sha256": teacher_state_before,
            "teacher_state_digest_after_sha256": teacher_after,
            "teacher_forward_shape": [16, 3, 32, 32],
            "teacher_forward_output_semantics": "epsilon prediction from the final P10 EMA Full DeMe checkpoint",
            "active": active,
            "sample_rows": rows,
        }
        bins.append(bin_record)
        all_rows.extend(rows)
        print(
            f"B{bin_index} student={student_mse:.9f} teacher={expert_mse:.9f} "
            f"gain={relative_gain:.6f} disagreement={disagreement_mse:.9g} active={active}",
            flush=True,
        )
    student_after = state_digest(student)
    if student_before != student_after:
        raise RuntimeError("P11 Student state changed during the no-grad diagnostic")
    alpha_digest = sha256_tensor(alpha.detach().cpu())
    diagnostic = {
        "task": "DeMe-P16 fixed 512-image timestep expert gate diagnostic",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {
            "path": str(TEST_DIR.resolve()),
            "manifest_path": str((TEST_DIR / "dataset_manifest.json").resolve()),
            "manifest_sha256": sha256_file(TEST_DIR / "dataset_manifest.json"),
            "split": "CIFAR-10 test",
            "images_total": 10_000,
            "images_selected": 512,
            "indices_seed": 20261118,
            "indices": inputs["indices"].tolist(),
            "indices_sha256_tensor_bytes": inputs["index_sha256"],
            "selected_image_records": inputs["image_records"],
            "selected_image_records_sha256": sha256_json(inputs["image_records"]),
            "normalization": "P10 torchvision Resize(32,BILINEAR), RandomCrop(32), ToTensor, Normalize([0.5],[0.5]); CIFAR images RGB 32x32",
        },
        "sampling": {
            "bins": [list(value) for value in RANGES],
            "images_per_bin": 128,
            "noise_repeats_per_image": 2,
            "noise_samples_total": 1024,
            "timestep_seed": 20261119,
            "timestep_sha256_tensor_bytes": inputs["timestep_sha256"],
            "timesteps_by_selected_image": inputs["clean_timesteps"].tolist(),
            "noise_seed": 20261120,
            "noise_tensor_sha256": inputs["noise_sha256"],
            "noise_layout": "image-major, two independent FP32 epsilon tensors per selected image; x0 and sampled t repeated twice",
            "sample_image_indices": inputs["image_indices"].tolist(),
            "sample_repeat_ids": inputs["repeat_ids"].tolist(),
            "sample_timesteps": inputs["timesteps"].tolist(),
        },
        "noise_schedule": {
            "source": "P10 train_unconditional_deme_full.py DDPMScheduler(num_train_timesteps=1000,beta_schedule=linear,prediction_type=epsilon)",
            "num_train_timesteps": 1000,
            "beta_schedule": "linear",
            "prediction_type": "epsilon",
            "scheduler_config": dict(scheduler.config),
            "alpha_bar_tensor_sha256": alpha_digest,
            "implementation": "Diffusers DDPMScheduler.add_noise",
        },
        "forward": {
            "precision": "float32",
            "batch_size": 16,
            "gradients": "disabled",
            "sample_shape": [1024, 3, 32, 32],
            "noisy_input_sha256": sha256_tensor(xt.detach().cpu()),
            "student_state_digest_before_sha256": student_before,
            "student_state_digest_after_sha256": student_after,
            "student_checkpoint_forward_audit": student_meta,
        },
        "bins": bins,
        "all_sample_rows_count": len(all_rows),
        "all_metrics_finite": all(record["all_metrics_finite"] for record in bins),
        "gpu_uuid": GPU_UUID,
        "gpu_before": gpu_before,
        "gpu_after": gpu_status(),
    }
    gate_di = {
        "task": "DeMe-P16 preregistered gate decision",
        "preregistration": "DEME_P16_TASK_PACKAGE/P16_预注册参数摘要.json",
        "identity_audit_passed": True,
        "all_metrics_finite": diagnostic["all_metrics_finite"],
        "thresholds": {
            "active_relative_gain_min": 0.01,
            "active_disagreement_mse_strict_min": 1e-10,
            "minimum_active_bins": 2,
            "active_gain_mean_min": 0.01,
        },
        "bins": [
            {
                key: record[key]
                for key in (
                    "bin", "timestep_range", "unique_images", "noise_samples", "timestep_min", "timestep_max",
                    "student_epsilon_mse", "expert_epsilon_mse", "relative_gain",
                    "student_expert_disagreement_mse", "all_metrics_finite", "active",
                )
            }
            for record in bins
        ],
        "active_bins": [index for index, record in enumerate(bins) if record["active"]],
        "active_bin_count": sum(record["active"] for record in bins),
        "mean_relative_gain_active_bins": finite_number(
            np.mean([record["relative_gain"] for record in bins if record["active"]], dtype=np.float64)
        ) if any(record["active"] for record in bins) else None,
        "gate_pass": False,
        "training_authorized_by_gate": False,
        "diagnostic_path": str((RUNS_GATE / "gate_diagnostic.json").resolve()),
        "diagnostic_sha256": None,
        "decision": None,
        "gate_write_precedes_training": True,
    }
    gate_di["gate_pass"] = bool(
        gate_di["identity_audit_passed"]
        and gate_di["all_metrics_finite"]
        and gate_di["active_bin_count"] >= 2
        and gate_di["mean_relative_gain_active_bins"] is not None
        and gate_di["mean_relative_gain_active_bins"] >= 0.01
    )
    gate_di["training_authorized_by_gate"] = gate_di["gate_pass"]
    gate_di["decision"] = "PASS" if gate_di["gate_pass"] else "FAIL"
    return diagnostic, gate_di, student_meta


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    RUNS_GATE.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    partial = {"task": "DeMe-P16 asset identity and fixed gate", "status": "running"}
    gpu_before = None
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("P16 must expose only the authorized GPU through CUDA_VISIBLE_DEVICES")
        if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
            raise RuntimeError(f"Unexpected visible CUDA device: {torch.cuda.get_device_name(0)}")
        gpu_before = wait_for_gpu(4000)
        expected_merge = json.loads(MERGE_REGISTRY.read_text(encoding="utf-8"))["ema"]["0.5"]
        if expected_merge["weights"] != [0.125, 0.125, 0.125, 0.125]:
            raise RuntimeError(f"P11 s=0.5 registry has unexpected weights: {expected_merge['weights']}")
        if Path(expected_merge["model_checkpoint"]).resolve() != STUDENT.resolve():
            raise RuntimeError("P11 s=0.5 registry points to a different checkpoint")
        student_meta = checkpoint_meta(STUDENT, EXPECTED_STUDENT_SHA)
        base_meta = checkpoint_meta(BASE / "diffusion_pytorch_model.bin", EXPECTED_BASE_SHA)
        teacher_audits = []
        for index in range(4):
            model, audit = load_teacher(index)
            teacher_audits.append(audit)
            del model
        merge_branches = expected_merge["branch_checkpoint_sha256"]
        actual_branches = [audit["checkpoint"]["sha256"] for audit in teacher_audits]
        if merge_branches != list(EXPECTED_TEACHER_SHAS) or actual_branches != merge_branches:
            raise RuntimeError("P11 s=0.5 branch references do not match the four verified P10 experts")
        inputs = fixed_gate_inputs()
        student = torch.load(STUDENT, map_location="cpu")
        if not isinstance(student, torch.nn.Module):
            raise RuntimeError("P11 Student checkpoint is not the complete serialized U-Net instance")
        if getattr(student, "adapter_list", None) is None or len(student.adapter_list) != 9:
            raise RuntimeError("P11 Student complete U-Net does not retain exactly nine Projection layers")
        if sum(parameter.numel() for parameter in student.parameters()) != 36_237_827:
            raise RuntimeError("P11 Student parameter count differs from the P10 full DeMe architecture")
        student.eval()
        actual_student_state_digest = state_digest(student)
        if actual_student_state_digest != expected_merge["merged_state_sha256"]:
            raise RuntimeError(
                "P11 Student tensor state digest differs from the P11 merge registry: "
                f"{actual_student_state_digest} != {expected_merge['merged_state_sha256']}"
            )
        asset_registry = {
            "task": "DeMe-P16 asset identity and strict forward audit",
            "status": "passed",
            "base": {
                **base_meta,
                "directory": str(BASE.resolve()),
                "manifest_path": str((BASE / "p10_base_manifest.json").resolve()),
                "manifest_sha256": sha256_file(BASE / "p10_base_manifest.json"),
                "parameter_count": 35_746_307,
            },
            "student": {
                **student_meta,
                "p11_checkpoint_kind": "complete serialized U-Net instance loaded with torch.load(map_location=cpu)",
                "merge_scale": 0.5,
                "merge_weights": expected_merge["weights"],
                "p11_registry_entry_sha256": expected_merge["model_sha256"],
                "p11_registry_merged_state_sha256": expected_merge["merged_state_sha256"],
                "loaded_state_values_sha256": actual_student_state_digest,
                "loaded_state_matches_p11_registry": True,
                "parameter_count": sum(parameter.numel() for parameter in student.parameters()),
                "projection_count": len(student.adapter_list),
                "state_tensor_count": len(student.state_dict()),
                "state_schema": model_schema(student),
            },
            "teachers": teacher_audits,
            "model_constructor": {
                "source": "P10 trainer: DDPMPipeline.from_pretrained(EMA base).unet; model.add_adapters(); strict state load",
                "trainer_path": str((ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py").resolve()),
                "trainer_sha256": sha256_file(ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py"),
                "patched_unet_path": str((FIXED / "diffusers/models/unet_2d.py").resolve()),
                "patched_unet_sha256": sha256_file(FIXED / "diffusers/models/unet_2d.py"),
                "projection_layers": 9,
                "parameter_count": 36_237_827,
            },
            "p10_execution_source": {
                "branch_root": str(P10_RUN.resolve()),
                "p10_acceptance_record": str((P10 / "验收/02_EMA_FULL_DEME_TRAINING.md").resolve()),
                "p10_run_sequence_log": str((P10_RUN / "run_sequence.log").resolve()),
            },
            "p11_merge_registry_sha256": sha256_file(MERGE_REGISTRY),
            "student_sha256_matches_preregistration": True,
            "all_teacher_sha256_match_preregistered_p10_branches": True,
            "all_teacher_state_loads_strict": True,
            "all_teacher_outputs_are_epsilon_shape_3x32x32": True,
            "script_sha256": sha256_file(Path(__file__).resolve()),
        }
        diagnostic, gate, student_forward_audit = evaluate_gate(inputs, student, teacher_audits, gpu_before)
        asset_registry["student"]["forward_audit"] = student_forward_audit
        for index, teacher_record in enumerate(asset_registry["teachers"]):
            teacher_record["forward_audit"] = {
                "evaluated_on_authorized_gpu": True,
                "bin": BIN_NAMES[index],
                "output_shape": [16, 3, 32, 32],
                "output_finite": diagnostic["bins"][index]["all_metrics_finite"],
                "output_semantics": "epsilon prediction",
                "no_grad": True,
                "parameters_frozen": True,
                "state_unchanged": diagnostic["bins"][index]["teacher_state_digest_before_sha256"]
                == diagnostic["bins"][index]["teacher_state_digest_after_sha256"],
            }
        gate["diagnostic_sha256"] = sha256_json(diagnostic)
        diagnostic["asset_registry_sha256"] = sha256_json(asset_registry)
        diagnostic["elapsed_seconds"] = round(time.time() - started, 3)
        gate["elapsed_seconds"] = diagnostic["elapsed_seconds"]
        write_json(DATA_OUT / "asset_registry.json", asset_registry)
        write_json(RUNS_GATE / "gate_diagnostic.json", diagnostic)
        gate["diagnostic_sha256"] = sha256_file(RUNS_GATE / "gate_diagnostic.json")
        write_json(RUNS_GATE / "gate_decision.json", gate)
        decision_sha = sha256_file(RUNS_GATE / "gate_decision.json")
        (RUNS_GATE / "gate_decision.sha256").write_text(f"{decision_sha}  gate_decision.json\n", encoding="utf-8")
        write_json(DATA_OUT / "gate_diagnostic.json", diagnostic)
        write_json(DATA_OUT / "gate_decision.json", gate)
        (DATA_OUT / "gate_decision.sha256").write_text(f"{decision_sha}  gate_decision.json\n", encoding="utf-8")
        print(f"GATE_{gate['decision']} active_bins={gate['active_bins']} sha256={decision_sha}", flush=True)
        return 0
    except Exception as exc:
        partial.update(
            {
                "status": "FAIL",
                "identity_audit_passed": False,
                "gate_pass": False,
                "active_bins": [],
                "training_authorized_by_gate": False,
                "failure_type": type(exc).__name__,
                "failure_message": str(exc),
                "gpu_before": gpu_before,
                "elapsed_seconds": round(time.time() - started, 3),
                "script_sha256": sha256_file(Path(__file__).resolve()),
            }
        )
        write_json(DATA_OUT / "asset_registry.json", partial)
        write_json(RUNS_GATE / "gate_diagnostic.json", {"status": "not_completed", "failure": partial})
        gate_failure = {
            "task": "DeMe-P16 preregistered gate decision",
            "decision": "FAIL",
            "gate_pass": False,
            "identity_audit_passed": False,
            "all_metrics_finite": False,
            "active_bins": [],
            "active_bin_count": 0,
            "training_authorized_by_gate": False,
            "failure_type": type(exc).__name__,
            "failure_message": str(exc),
            "gate_write_precedes_training": True,
        }
        write_json(RUNS_GATE / "gate_decision.json", gate_failure)
        decision_sha = sha256_file(RUNS_GATE / "gate_decision.json")
        (RUNS_GATE / "gate_decision.sha256").write_text(f"{decision_sha}  gate_decision.json\n", encoding="utf-8")
        write_json(DATA_OUT / "gate_decision.json", gate_failure)
        (DATA_OUT / "gate_decision.sha256").write_text(f"{decision_sha}  gate_decision.json\n", encoding="utf-8")
        print(f"GATE_FAIL identity_or_diagnostic_failure={type(exc).__name__}: {exc}", flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
