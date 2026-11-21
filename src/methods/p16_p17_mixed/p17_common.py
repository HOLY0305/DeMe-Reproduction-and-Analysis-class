"""Shared, fixed-identity helpers for the preregistered P17 A/B run."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/raid/huanghonglin/workspace/Generative")
P17 = ROOT / "deliverables/DEME_POSTMERGE_KD_AB_P17_20261118"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P16 = ROOT / "deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118"
P15 = ROOT / "deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117"
EXPERIMENT = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022"
FIXED = ROOT / "deliverables/P06_20261020_01/source/patched"
GPU_UUID = "GPU-a413347d-e341-ea31-7b08-2edac0221c5b"
BASE_DIR = P10 / "assets/ema_converted_base"
BASE_CKPT = BASE_DIR / "diffusion_pytorch_model.bin"
STUDENT_CKPT = P11 / "runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
P11_MERGE_REGISTRY = P11 / "runs/merge_models/merge_registry.json"
P11_BASELINE_RESULT = P11 / "runs/evaluations/scale_s0p5_P50_confirm50000_seed20261024/result.json"
REFERENCE = EXPERIMENT / "runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
TRAIN_DIR = EXPERIMENT / "assets/cifar10/cifar10_imagefolder_train"
PRE_REG = P17 / "protocol/P17_PREREGISTRATION.json"
INDEX_STREAM_PATH = P17 / "runs/preflight/image_index_stream.npy"
EVENT_HASH_PATH = P17 / "runs/preflight/expected_input_event_sha256.json"
INPUT_MANIFEST_PATH = P17 / "验收/data/input_stream_manifest.json"
RANGES = ((0, 250), (250, 500), (500, 750), (750, 1000))
BRANCH_SHA256 = (
    "80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5",
    "ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d",
    "5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e",
    "2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5",
)
EXPECTED_BASE_SHA256 = "7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9"
EXPECTED_STUDENT_SHA256 = "49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2"
P16_GATE_SHA256 = "ec51608f41416a91629b133977f3f7977fdc01651783c4c7ea0730b69b86193c"

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(FIXED) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(FIXED))

import numpy as np
import torch
from diffusers import DDPMPipeline
from PIL import Image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(value.dtype).encode("ascii"))
        h.update(json.dumps(list(value.shape)).encode("ascii"))
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def state_schema(model: torch.nn.Module) -> list[dict]:
    return [
        {"key": key, "shape": list(value.shape), "dtype": str(value.dtype)}
        for key, value in sorted(model.state_dict().items())
    ]


def file_record(path: Path, expected_sha: str | None = None) -> dict:
    digest = sha256_file(path)
    if expected_sha and digest != expected_sha:
        raise RuntimeError(f"SHA256 mismatch at {path}: {digest} != {expected_sha}")
    return {"path": str(path.resolve()), "sha256": digest, "size_bytes": path.stat().st_size}


def gpu_status() -> dict:
    import subprocess
    row = subprocess.check_output(
        ["nvidia-smi", "-i", GPU_UUID, "--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {
        "uuid": row[0].strip(), "name": row[1].strip(),
        "memory_used_mib": int(row[2]), "memory_free_mib": int(row[3]),
        "utilization_percent": int(row[4]),
    }


def wait_for_gpu(min_free_mib: int = 4000) -> dict:
    while True:
        status = gpu_status()
        if status["memory_free_mib"] >= min_free_mib:
            return status
        print(f"Waiting for authorized GPU memory: {status['memory_free_mib']} MiB free; shared tasks untouched.", flush=True)
        time.sleep(30)


def check_environment() -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P17 must expose only the authorized GPU via CUDA_VISIBLE_DEVICES")
    if torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError(f"Unexpected visible GPU: {torch.cuda.get_device_name(0)}")
    import diffusers
    import torchvision
    import pytorch_fid
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "diffusers_source": str(Path(diffusers.__file__).resolve()),
        "torchvision": torchvision.__version__,
        "pytorch_fid_source": str(Path(pytorch_fid.__file__).resolve()),
        "pytorch_fid_version_expected": "0.3.0",
        "cuda_visible_device_count": torch.cuda.device_count(),
        "cuda_device_name": torch.cuda.get_device_name(0),
        "authorized_gpu_uuid": GPU_UUID,
    }


def teacher_checkpoint(index: int) -> Path:
    return P10_RUN / f"branch_{index:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"


def load_student_cpu() -> torch.nn.Module:
    model = torch.load(STUDENT_CKPT, map_location="cpu")
    if not isinstance(model, torch.nn.Module):
        raise RuntimeError("P11 s=0.5 checkpoint is not a complete serialized U-Net instance")
    if getattr(model, "adapter_list", None) is None or len(model.adapter_list) != 9:
        raise RuntimeError("P11 Student is missing its original nine Projection modules")
    return model


def load_teacher_cpu(index: int) -> tuple[torch.nn.Module, dict]:
    low, high = RANGES[index]
    branch = P10_RUN / f"branch_{index:02d}"
    status_path = branch / "status.txt"
    command_path = branch / "command.txt"
    checkpoint = teacher_checkpoint(index)
    status = status_path.read_text(encoding="utf-8").strip()
    if not status.startswith("COMPLETE updates=20000 "):
        raise RuntimeError(f"P10 B{index} status is not COMPLETE at 20,000 updates")
    status_hash = status.split("checkpoint_sha256=")[-1]
    ckpt_meta = file_record(checkpoint, BRANCH_SHA256[index])
    if status_hash != ckpt_meta["sha256"]:
        raise RuntimeError(f"P10 B{index} status/checkpoint SHA mismatch")
    command = command_path.read_text(encoding="utf-8")
    required = (
        "--num_iters 20000", "--use_ema", "--add_lora_layer", "--full_unet_finetune",
        f"--kd_low {low}", f"--kd_high {high}", f"--model_config_name_or_path {BASE_DIR}",
    )
    if any(token not in command for token in required):
        raise RuntimeError(f"P10 B{index} command does not prove the expected original EMA expert identity")

    # This mirrors P10/P16: load the EMA base U-Net, insert nine identity Projection layers once,
    # then require a key/shape/dtype exact state-dict match before strict loading.
    model = DDPMPipeline.from_pretrained(str(BASE_DIR), local_files_only=True).unet
    if model.adapter_list is not None:
        raise RuntimeError("fresh EMA base unexpectedly already has Projection modules")
    model.add_adapters()
    stored = torch.load(checkpoint, map_location="cpu")
    if isinstance(stored, torch.nn.Module):
        stored = stored.state_dict()
    target = model.state_dict()
    if set(stored) != set(target):
        raise RuntimeError(f"P10 B{index} key mismatch: missing={set(target)-set(stored)}, unexpected={set(stored)-set(target)}")
    for key in target:
        if stored[key].shape != target[key].shape or stored[key].dtype != target[key].dtype:
            raise RuntimeError(f"P10 B{index} shape/dtype mismatch at {key}")
    incompatible = model.load_state_dict(stored, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"P10 B{index} strict load returned {incompatible}")
    model.requires_grad_(False)
    model.eval()
    if any(parameter.requires_grad for parameter in model.parameters()) or model.training:
        raise RuntimeError(f"P10 B{index} was not frozen/eval after loading")
    schema = state_schema(model)
    audit = {
        "branch": f"B{index}", "timestep_range": [low, high],
        "checkpoint": ckpt_meta, "command_path": str(command_path.resolve()),
        "command_sha256": sha256_file(command_path), "status_path": str(status_path.resolve()),
        "status": status, "state_dict_load": "strict=True", "loaded_tensor_count": len(schema),
        "state_schema_sha256": sha256_json(schema), "state_schema": schema,
        "state_values_sha256": state_digest(model),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "projection_count": len(model.adapter_list),
        "eval": not model.training, "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
    }
    return model, audit


def event_image_indices(stream: torch.Tensor, microbatch_index: int) -> torch.Tensor:
    start = microbatch_index * 16
    return stream[start : start + 16].contiguous()


def make_event_inputs(stream: torch.Tensor, microbatch_index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    indices = event_image_indices(stream, microbatch_index)
    timestep_generator = torch.Generator(device="cpu").manual_seed(20261122 + microbatch_index)
    noise_generator = torch.Generator(device="cpu").manual_seed(20261123 + microbatch_index)
    timesteps = torch.randint(0, 1000, (16,), generator=timestep_generator, dtype=torch.long)
    epsilon = torch.randn((16, 3, 32, 32), generator=noise_generator, dtype=torch.float32)
    digest = hashlib.sha256()
    digest.update(b"P17_INPUT_EVENT_V1\0")
    digest.update(np.asarray([microbatch_index], dtype=np.int64).tobytes())
    digest.update(indices.numpy().tobytes())
    digest.update(timesteps.numpy().tobytes())
    digest.update(epsilon.contiguous().numpy().tobytes())
    return indices, timesteps, epsilon, digest.hexdigest()


def build_index_stream(length: int = 128_000) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(20261121)
    pieces = []
    remaining = length
    while remaining > 0:
        permutation = torch.randperm(50_000, generator=generator, dtype=torch.long)
        take = min(remaining, 50_000)
        pieces.append(permutation[:take])
        remaining -= take
    return torch.cat(pieces).contiguous()


def load_train_images() -> torch.Tensor:
    paths = sorted(TRAIN_DIR.glob("image_*.png"))
    if len(paths) != 50_000 or [p.name for p in paths[:3]] != ["image_00000.png", "image_00001.png", "image_00002.png"]:
        raise RuntimeError(f"Expected 50,000 sequential P10 CIFAR-10 train PNGs, found {len(paths)}")
    images = np.empty((50_000, 3, 32, 32), dtype=np.uint8)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if rgb.size != (32, 32):
                raise RuntimeError(f"Unexpected train image size at {path}: {rgb.size}")
            images[index] = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(images)


def prepare_clean_batch(train_images: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    # Exact P10 Resize/RandomCrop/ToTensor/Normalize semantics on already-32x32 RGB:
    # crop is a no-op, no horizontal flip flag was used, ToTensor scales by 255,
    # then Normalize([0.5],[0.5]) maps to [-1,1].
    return train_images.index_select(0, indices).to(torch.float32).div_(255.0).sub_(0.5).div_(0.5)


def extract_epsilon(output) -> torch.Tensor:
    if hasattr(output, "sample"):
        return output.sample
    if isinstance(output, tuple) and output:
        return output[0]
    raise RuntimeError("U-Net output does not expose the required epsilon prediction")


def teacher_target(teachers: list[torch.nn.Module], noisy: torch.Tensor, timesteps: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    target = torch.empty_like(noisy)
    counts = []
    with torch.no_grad():
        for index, (low, high) in enumerate(RANGES):
            mask = (timesteps >= low) & (timesteps < high)
            count = int(mask.sum().item())
            counts.append(count)
            if count:
                target[mask] = extract_epsilon(teachers[index](noisy[mask], timesteps[mask]))
    return target, counts


def loss_components(student: torch.nn.Module, teachers: list[torch.nn.Module] | None,
                    noisy: torch.Tensor, timesteps: torch.Tensor, epsilon: torch.Tensor,
                    lambda_kd: float = 0.25) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    prediction = extract_epsilon(student(noisy, timesteps)).float()
    if prediction.shape != epsilon.shape or not torch.isfinite(prediction).all():
        raise RuntimeError(f"Student epsilon output invalid: {tuple(prediction.shape)}")
    noise_per_sample = (prediction - epsilon).square().flatten(1).mean(1)
    loss_noise = noise_per_sample.mean()
    if teachers is None:
        zero = torch.zeros((), device=prediction.device, dtype=prediction.dtype)
        return loss_noise, zero, loss_noise, [0, 0, 0, 0]
    target, counts = teacher_target(teachers, noisy, timesteps)
    if not torch.isfinite(target).all():
        raise RuntimeError("Teacher epsilon target contains non-finite values")
    kd_per_sample = (prediction - target).square().flatten(1).mean(1)
    loss_kd = kd_per_sample.mean()
    return loss_noise, loss_kd, loss_noise + lambda_kd * loss_kd, counts


def assert_preregistration_frozen() -> dict:
    prereg = read_json(PRE_REG)
    if prereg["protocol_id"] != "P17_POSTMERGE_FOUR_EXPERT_KD_AB_V1":
        raise RuntimeError("Unexpected P17 preregistration identity")
    if prereg["training"]["updates_each"] != 2000 or prereg["training"]["kd_lambda"] != 0.25:
        raise RuntimeError("P17 fixed update budget or KD lambda changed")
    if prereg["teacher"]["selection_from_p16_gate"] is not False or prereg["teacher"]["all_bins_enabled"] is not True:
        raise RuntimeError("P17 must use all four fixed teachers without P16 gate selection")
    return prereg

