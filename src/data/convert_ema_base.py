#!/usr/bin/env python3
"""Create a strict-loadable P10 Diffusers snapshot from the P8 VainF EMA export.

Only the 48 attention parameter names are translated to the pinned local
Diffusers naming. Tensor values are not altered. The original Hub and EMA
assets remain untouched.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
FIXED_SOURCE = ROOT / "deliverables/P06_20261020_01/source/patched"
HUB = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167"
EMA = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/ema_diffusers/ddpm_ema_cifar10"
OUT = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base"
HUB_MANIFEST = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/model_manifest.json"
EMA_MANIFEST = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/source/ema_extracted_manifest.json"
EMA_DOWNLOAD_MANIFEST = ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/source/ema_download_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    sys.path.insert(0, str(FIXED_SOURCE))
    from diffusers import DDPMPipeline

    output_manifest = OUT / "p10_base_manifest.json"
    if output_manifest.exists():
        prior = json.loads(output_manifest.read_text())
        if prior.get("status") == "ready":
            print(json.dumps(prior, indent=2))
            return
        raise RuntimeError(f"Refusing to overwrite incomplete P10 base: {output_manifest}")

    source_state = torch.load(EMA / "unet/diffusion_pytorch_model.bin", map_location="cpu")
    replacements = ((".to_q.", ".query."), (".to_k.", ".key."),
                    (".to_v.", ".value."), (".to_out.0.", ".proj_attn."))
    mapped = {}
    for key, value in source_state.items():
        target_key = key
        for old, new in replacements:
            target_key = target_key.replace(old, new)
        if target_key in mapped:
            raise RuntimeError(f"Key collision while translating EMA state: {target_key}")
        mapped[target_key] = value.detach().cpu()

    # Load the pinned CIFAR architecture, then strictly replace every tensor.
    pipe = DDPMPipeline.from_pretrained(str(HUB), local_files_only=True)
    load_result = pipe.unet.load_state_dict(mapped, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(f"EMA strict load failed: {load_result}")
    state = pipe.unet.state_dict()
    if set(state) != set(mapped):
        raise RuntimeError("Loaded EMA state key set differs from the translated state")
    if any(not torch.equal(state[k].cpu(), mapped[k]) for k in state):
        raise RuntimeError("EMA tensor values changed during strict load")

    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model_index.json", "modeling_ddpm.py", "scheduler_config.json"):
        shutil.copy2(HUB / name, OUT / name)
    # Keep only .bin so the loader cannot accidentally prefer the Hub .safetensors.
    torch.save(state, OUT / "diffusion_pytorch_model.bin")

    reloaded = DDPMPipeline.from_pretrained(str(OUT), local_files_only=True)
    reloaded_state = reloaded.unet.state_dict()
    if set(reloaded_state) != set(mapped) or any(
        not torch.equal(reloaded_state[k].cpu(), mapped[k]) for k in mapped
    ):
        raise RuntimeError("Saved P10 EMA snapshot did not reload exactly")

    # Verify all nine DeMe projections are identity initialized and preserve the
    # base prediction on a deterministic CPU probe.
    import copy
    base_unet = copy.deepcopy(reloaded.unet).eval()
    student = reloaded.unet.eval()
    student.add_adapters()
    student.eval()
    x = torch.linspace(-1, 1, 2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    t = torch.tensor([17, 983], dtype=torch.long)
    with torch.inference_mode():
        base_out = base_unet(x, t).sample
        projected_out = student(x, t).sample
    identity_max_abs = float((base_out - projected_out).abs().max())
    if identity_max_abs > 1e-6:
        raise RuntimeError(f"Identity projection changed base output: max_abs={identity_max_abs}")
    projection_count = len(student.adapter_list)
    projection_parameters = sum(p.numel() for p in student.adapter_list.parameters())
    base_unet_parameters = sum(p.numel() for p in base_unet.parameters())
    total_parameters = sum(p.numel() for p in student.parameters())
    if projection_count != 9 or projection_parameters != 491520:
        raise RuntimeError(
            f"Unexpected CIFAR projection structure: layers={projection_count}, params={projection_parameters}"
        )

    hub_info = json.loads(HUB_MANIFEST.read_text())
    ema_info = json.loads(EMA_MANIFEST.read_text())
    ema_download_info = json.loads(EMA_DOWNLOAD_MANIFEST.read_text())
    manifest = {
        "status": "ready",
        "base": "VainF/Diff-Pruning v0.0.1 EMA export translated into pinned local Diffusers key naming",
        "hub_model_repo": hub_info["repo_id"],
        "hub_revision": hub_info["revision"],
        "hub_non_ema_checkpoint_sha256": next(x["sha256"] for x in hub_info["files"] if x["path"] == "diffusion_pytorch_model.bin"),
        "ema_source_archive_sha256": ema_download_info["sha256"],
        "ema_source_weight_sha256": sha256(EMA / "unet/diffusion_pytorch_model.bin"),
        "translated_checkpoint_sha256": sha256(OUT / "diffusion_pytorch_model.bin"),
        "ema_key_tensor_count": len(mapped),
        "strict_load": True,
        "reload_tensor_exact": True,
        "attention_key_renames": {"to_q": "query", "to_k": "key", "to_v": "value", "to_out.0": "proj_attn"},
        "base_unet_parameter_count": base_unet_parameters,
        "projection_layers": projection_count,
        "projection_parameter_count": projection_parameters,
        "full_student_parameter_count": total_parameters,
        "identity_projection_probe_max_abs": identity_max_abs,
        "scheduler_source": "Hub CIFAR config; beta_start=0.0001, beta_end=0.02, linear, 1000 steps; equal to EMA scheduler on beta/objective fields",
        "original_assets_modified": False,
        "output_files": ["config.json", "model_index.json", "modeling_ddpm.py", "scheduler_config.json", "diffusion_pytorch_model.bin"],
    }
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
