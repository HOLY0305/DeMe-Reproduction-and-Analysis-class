#!/usr/bin/env python3
"""Shared local identities, data stream, teacher routing, and atomic I/O for P19."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path("/raid/huanghonglin/workspace/Generative")
OUT = ROOT / "deliverables/DEME_P19_STABLE_POSTMERGE_KD_AB_20261119"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P17 = ROOT / "deliverables/DEME_POSTMERGE_KD_AB_P17_20261118"
P18 = ROOT / "deliverables/DEME_P17_DEGRADATION_DIAG_P18_20261119"
EXPERIMENT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022"
PATCHED = ROOT / "deliverables/P06_20261020_01/source/patched"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
BASE_DIR = P10 / "assets/ema_converted_base"
BASE_CKPT = BASE_DIR / "diffusion_pytorch_model.bin"
STUDENT_CKPT = P11 / "runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin"
REFERENCE = EXPERIMENT / "runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
TRAIN_DIR = EXPERIMENT / "assets/cifar10/cifar10_imagefolder_train"
INDEX_STREAM_PATH = P17 / "runs/preflight/image_index_stream.npy"
EVENT_HASH_PATH = P17 / "runs/preflight/expected_input_event_sha256.json"
P17_INPUT_MANIFEST_PATH = P17 / "验收/evidence/data/input_stream_manifest.json"
P11_RESULT_PATH = P11 / "runs/evaluations/scale_s0p5_P50_confirm50000_seed20261024/result.json"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
EXPECTED_STUDENT_SHA = "49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2"
EXPECTED_BASE_SHA = "7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9"
EXPECTED_EXPERT_SHA = [
    "80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5",
    "ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d",
    "5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e",
    "2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5",
]
EXPECTED_INPUT_AGGREGATE = "423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743"
RANGES = ((0, 250), (250, 500), (500, 750), (750, 1000))

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(PATCHED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(PATCHED))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import DDPMPipeline, DDPMScheduler  # noqa: E402
from diffusers.training_utils import EMAModel  # noqa: E402
from PIL import Image  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value, atomic: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if not atomic:
        path.write_text(text, encoding="utf-8")
        return
    fd, temp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
        fsync_dir(path.parent)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def state_schema(model: torch.nn.Module):
    return [{"key": k, "shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(model.state_dict().items())]


def file_record(path: Path, expected_sha256: str | None = None) -> dict:
    actual = sha256_file(path)
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size,
            "sha256": actual, "expected_sha256": expected_sha256,
            "matches_expected": expected_sha256 is None or actual == expected_sha256}


def gpu_status() -> dict:
    import subprocess
    row = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID,
         "--query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {"timestamp": row[0].strip(), "uuid": row[1].strip(), "name": row[2].strip(),
            "memory_used_mib": int(row[3]), "memory_free_mib": int(row[4]),
            "utilization_percent": int(row[5])}


def validate_gpu(min_free_mib: int = 3500) -> dict:
    status = gpu_status()
    if status["uuid"] != GPU_UUID or status["name"] != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected authorized GPU identity: {status}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P19 requires exactly the preregistered GPU visible")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("Visible CUDA device is not the authorized Tesla V100")
    if status["memory_free_mib"] < min_free_mib:
        raise RuntimeError(f"Authorized GPU free memory {status['memory_free_mib']} MiB < {min_free_mib} MiB")
    return status


def student_model(path: Path = STUDENT_CKPT, expected_sha: str = EXPECTED_STUDENT_SHA) -> torch.nn.Module:
    record = file_record(path, expected_sha)
    if not record["matches_expected"]:
        raise RuntimeError(f"P11 Student SHA mismatch: {record}")
    model = torch.load(path, map_location="cpu")
    if not isinstance(model, torch.nn.Module):
        raise RuntimeError("P11 checkpoint is not a complete serialized U-Net module")
    if len(getattr(model, "adapter_list", []) or []) != 9:
        raise RuntimeError("P11 Student does not have exactly nine Projection modules")
    if len(model.state_dict()) != 337 or sum(p.numel() for p in model.parameters()) != 36_237_827:
        raise RuntimeError("P11 Student architecture differs from the registered schema")
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise RuntimeError("P11 Student contains NaN/Inf")
    return model


def load_base_teacher() -> torch.nn.Module:
    record = file_record(BASE_CKPT, EXPECTED_BASE_SHA)
    if not record["matches_expected"]:
        raise RuntimeError("P10 base Teacher checkpoint SHA mismatch")
    teacher = DDPMPipeline.from_pretrained(str(BASE_DIR), local_files_only=True).unet
    if getattr(teacher, "adapter_list", None) is not None:
        raise RuntimeError("P10 base Teacher unexpectedly contains Projection modules")
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


def expert_checkpoint(index: int) -> Path:
    return P10_RUN / f"branch_{index:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"


def load_expert(index: int):
    if index < 0 or index >= 4:
        raise IndexError(index)
    branch = P10_RUN / f"branch_{index:02d}"
    status_path, command_path = branch / "status.txt", branch / "command.txt"
    status = status_path.read_text(encoding="utf-8").strip()
    if not status.startswith("COMPLETE updates=20000 "):
        raise RuntimeError(f"P10 B{index} status is not a completed 20,000-update EMA run")
    command = command_path.read_text(encoding="utf-8")
    low, high = RANGES[index]
    for token in ("--num_iters 20000", "--use_ema", "--add_lora_layer", "--full_unet_finetune",
                  f"--kd_low {low}", f"--kd_high {high}", f"--model_config_name_or_path {BASE_DIR}"):
        if token not in command:
            raise RuntimeError(f"P10 B{index} command missing provenance token: {token}")
    path = expert_checkpoint(index)
    record = file_record(path, EXPECTED_EXPERT_SHA[index])
    if not record["matches_expected"]:
        raise RuntimeError(f"P10 B{index} checkpoint SHA mismatch: {record}")
    if status.split("checkpoint_sha256=")[-1] != record["sha256"]:
        raise RuntimeError(f"P10 B{index} status/checkpoint hash mismatch")

    # Mirrors P10 trainer loading: load the EMA base U-Net, add its nine identity
    # Projection modules once, and strictly load the saved EMA branch state.
    model = DDPMPipeline.from_pretrained(str(BASE_DIR), local_files_only=True).unet
    if getattr(model, "adapter_list", None) is not None:
        raise RuntimeError("Fresh P10 base U-Net already has adapters")
    model.add_adapters()
    stored = torch.load(path, map_location="cpu")
    if isinstance(stored, torch.nn.Module):
        stored = stored.state_dict()
    target = model.state_dict()
    if set(stored) != set(target):
        raise RuntimeError(f"P10 B{index} key mismatch: missing={set(target)-set(stored)}, unexpected={set(stored)-set(target)}")
    for key in target:
        if stored[key].shape != target[key].shape or stored[key].dtype != target[key].dtype:
            raise RuntimeError(f"P10 B{index} state schema mismatch at {key}")
    model.load_state_dict(stored, strict=True)
    model.requires_grad_(False)
    model.eval()
    if len(model.state_dict()) != 337 or len(model.adapter_list) != 9:
        raise RuntimeError(f"P10 B{index} model schema is not 337 tensors / 9 Projections")
    audit = {
        "branch": f"B{index}", "bin": [low, high], "checkpoint": record,
        "status_path": str(status_path.resolve()), "status_sha256": sha256_file(status_path), "status": status,
        "command_path": str(command_path.resolve()), "command_sha256": sha256_file(command_path),
        "strict_state_load": True, "tensor_count": len(model.state_dict()),
        "state_schema_sha256": sha256_json(state_schema(model)), "state_values_sha256": state_digest(model),
        "parameter_count": sum(p.numel() for p in model.parameters()), "projection_count": len(model.adapter_list),
        "frozen": all(not p.requires_grad for p in model.parameters()), "eval": not model.training,
    }
    return model, audit


def load_train_images() -> torch.Tensor:
    manifest = read_json(TRAIN_DIR / "dataset_manifest.json")
    paths = sorted(TRAIN_DIR.glob("image_*.png"), key=lambda x: x.name)
    if manifest.get("images") != 50000 or manifest.get("split") not in (None, "train") or len(paths) != 50000:
        raise RuntimeError("P10 CIFAR-10 train ImageFolder cache identity/count mismatch")
    if [path.name for path in paths[:3]] != ["image_00000.png", "image_00001.png", "image_00002.png"]:
        raise RuntimeError("P10 train cache is not in its registered ordered image format")
    images = np.empty((50000, 3, 32, 32), dtype=np.uint8)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if rgb.size != (32, 32):
                raise RuntimeError(f"Unexpected P10 train image size: {path} {rgb.size}")
            images[index] = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(images)


def make_event_inputs(index_stream: torch.Tensor, event_index: int):
    indices = index_stream[event_index * 16:(event_index + 1) * 16].contiguous()
    tgen = torch.Generator(device="cpu").manual_seed(20261122 + event_index)
    egen = torch.Generator(device="cpu").manual_seed(20261123 + event_index)
    timesteps = torch.randint(0, 1000, (16,), generator=tgen, dtype=torch.long)
    epsilon = torch.randn((16, 3, 32, 32), generator=egen, dtype=torch.float32)
    digest = hashlib.sha256()
    digest.update(b"P17_INPUT_EVENT_V1\0")
    digest.update(np.asarray([event_index], dtype=np.int64).tobytes())
    digest.update(indices.numpy().tobytes())
    digest.update(timesteps.numpy().tobytes())
    digest.update(epsilon.contiguous().numpy().tobytes())
    return indices, timesteps, epsilon, digest.hexdigest()


def prepare_clean_batch(train_images: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    # Exact P10 Resize32 / RandomCrop32 no-op / no flip / ToTensor / Normalize semantics.
    return train_images.index_select(0, indices).to(torch.float32).div_(255.0).sub_(0.5).div_(0.5)


def extract_epsilon(output) -> torch.Tensor:
    if hasattr(output, "sample"):
        return output.sample
    if isinstance(output, tuple) and output:
        return output[0]
    raise RuntimeError("Diffusion model output has no sample field")


def base_prediction(base_teacher, noisy: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        output = extract_epsilon(base_teacher(noisy, timesteps))
    if not torch.isfinite(output).all():
        raise RuntimeError("P10 base Teacher produced non-finite epsilon")
    return output.detach()


def expert_prediction(experts, noisy: torch.Tensor, timesteps: torch.Tensor):
    target = torch.empty_like(noisy)
    counts = [0, 0, 0, 0]
    with torch.no_grad():
        for index, (low, high) in enumerate(RANGES):
            mask = (timesteps >= low) & (timesteps < high)
            count = int(mask.sum().item())
            counts[index] = count
            if count:
                target[mask] = extract_epsilon(experts[index](noisy[mask], timesteps[mask]))
    if not torch.isfinite(target).all():
        raise RuntimeError("Routed P10 expert output contains non-finite values")
    return target.detach(), counts


def losses(student, base_teacher, experts, noisy, timesteps, epsilon, expert_lambda: float):
    prediction = extract_epsilon(student(noisy, timesteps)).float()
    if prediction.shape != epsilon.shape or not torch.isfinite(prediction).all():
        raise RuntimeError(f"Student epsilon output invalid: shape={tuple(prediction.shape)}")
    per_sample_noise = (prediction - epsilon).square().flatten(1).mean(1)
    noise_loss = per_sample_noise.mean()
    target_base = base_prediction(base_teacher, noisy, timesteps)
    per_sample_base = (prediction - target_base).square().flatten(1).mean(1)
    base_loss = per_sample_base.mean()
    if experts is None:
        expert_loss = torch.zeros((), device=prediction.device, dtype=prediction.dtype)
        route_counts = [0, 0, 0, 0]
    else:
        target_expert, route_counts = expert_prediction(experts, noisy, timesteps)
        expert_loss = (prediction - target_expert).square().flatten(1).mean(1).mean()
    total = noise_loss + base_loss + float(expert_lambda) * expert_loss
    if not (torch.isfinite(noise_loss) and torch.isfinite(base_loss) and torch.isfinite(expert_loss) and torch.isfinite(total)):
        raise RuntimeError("P19 training loss is not finite")
    return {"prediction": prediction, "noise": noise_loss, "base": base_loss,
            "expert": expert_loss, "total": total, "route_counts": route_counts}


def scheduler() -> DDPMScheduler:
    return DDPMScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                          beta_schedule="linear", prediction_type="epsilon")


def ema_resolved_values() -> dict:
    # Values are tied to P10's actual constructor call and the imported Diffusers source.
    return {
        "class": "diffusers.training_utils.EMAModel",
        "explicit_P10_arguments": {
            "decay": 0.9999, "use_ema_warmup": True, "inv_gamma": 1.0,
            "power": 0.75, "model_cls": "UNet2DModel", "model_config": "model.config",
        },
        "P10_default_arguments_verified_from_imported_source": {
            "min_decay": 0.0, "update_after_step": 0, "initial_device": "CPU before .to(accelerator.device)",
        },
        "initial_shadow": "clone of all model.parameters() after nine Projections have been added; step 0 equals raw Student",
        "ema_step_call": "after a successful synchronized optimizer update; only if optimizer step was not skipped",
        "P10_call_order": ["optimizer.step", "lr_scheduler.step", "optimizer.zero_grad", "EMAModel.step(model.parameters())"],
        "P10_shadow_update_rule": "optimization_step += 1; d=get_decay(step); for requires_grad p: s -= (1-d)*(s-p)",
        "decay_rule": "step=max(0, optimization_step-update_after_step-1); if step<=0 d=0 else d=min(1-(1+step/inv_gamma)^(-power),decay), then max(d,min_decay)",
        "tracking": "all Student parameters, including nine Projection modules",
    }

