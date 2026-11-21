#!/usr/bin/env python3
"""DeMe-P19 fixed A/B workflow. All writable artifacts stay under the P19 output root."""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import shlex
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
import p19_common as c
Image = c.Image  # Used only by the post-run sample format/hash audit.

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMPipeline, DDIMScheduler, UNet2DModel
from diffusers.optimization import get_scheduler


PREREG_PATH = c.OUT / "protocol/P19_PREREGISTRATION.json"
PACKAGE_MANIFEST_PATH = c.OUT / "protocol/PACKAGE_MANIFEST.json"
TRAIN_BATCH = 16
GRAD_ACCUM = 4
FALLBACK_BATCH = 8
FALLBACK_ACCUM = 8
TRAIN_SEED = 20261118
FID_SEED = 20261024
FID_COUNT = 50000
FID_BATCH = 16
FID_BATCHES = 3125
P11_FID_BASELINE = 5.408982766483007


class P19Blocked(RuntimeError):
    def __init__(self, status: str, message: str, code: int = 2):
        super().__init__(message)
        self.status = status
        self.code = code


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_json(path: Path, value) -> None:
    c.write_json(path, value, atomic=True)


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        c.fsync_dir(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def root_status(status: str, stage: str, **extra) -> None:
    payload = {"protocol_id": "P19_STABLE_POSTMERGE_FOUR_EXPERT_KD_AB_V1", "status": status,
               "last_stage": stage, "updated_utc": utc_now(), "pid": os.getpid(),
               "tmux": os.environ.get("TMUX"), "gpu_uuid": c.GPU_UUID}
    payload.update(extra)
    atomic_json(c.OUT / "STATUS.json", payload)


def stage_record(stage: str, status: str, **extra) -> None:
    payload = {"stage": stage, "status": status, "updated_utc": utc_now(), "pid": os.getpid()}
    payload.update(extra)
    atomic_json(c.OUT / "runs" / stage / "stage_status.json", payload)


def write_heartbeat(stage: str, variant: str | None = None, step: int | None = None, **extra) -> None:
    payload = {"status": "RUNNING", "stage": stage, "variant": variant,
               "optimizer_updates": step, "updated_utc": utc_now(), "pid": os.getpid(),
               "tmux": os.environ.get("TMUX"), "gpu": c.gpu_status()}
    payload.update(extra)
    atomic_json(c.OUT / "STATUS.json", payload)
    atomic_json(c.OUT / "logs/heartbeat.json", payload)


def append_jsonl(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def canonical_hash(value) -> str:
    return c.sha256_json(value)


def load_prereg():
    return c.read_json(PREREG_PATH)


def p10_trainer_path() -> Path:
    return c.ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py"


def relevant_sources():
    return {
        "P10_launcher": c.P10 / "scripts/run_ema_full_deme.sh",
        "P10_run_config": c.P10_RUN / "run_config.txt",
        "P10_branch0_command": c.P10_RUN / "branch_00/command.txt",
        "P10_trainer": p10_trainer_path(),
        "P10_teacher_forward_helper": c.PATCHED / "train_unconditional_deme.py",
        "P10_teacher_contracts": c.PATCHED / "deme_contracts.py",
        "Diffusers_EMAModel": c.PATCHED / "diffusers/training_utils.py",
        "P11_merge_registry": c.P11 / "runs/merge_models/merge_registry.json",
        "P11_sampler": c.P11 / "scripts/run_p11_sampling.py",
        "P17_trainer": c.P17 / "scripts/train_p17.py",
        "P17_common": c.P17 / "scripts/p17_common.py",
        "P17_FID_wrapper": c.P17 / "scripts/run_p17_fid50k.py",
        "P17_input_manifest": c.P17_INPUT_MANIFEST_PATH,
        "P17_event_hash_file": c.EVENT_HASH_PATH,
        "P18_evaluator_probe": c.P18 / "evidence/evaluator_probe.json",
        "P18_protocol_matrix": c.P18 / "验收/01_PROTOCOL_DIFF_MATRIX.md",
    }


def snapshot_sources() -> dict:
    source_root = c.OUT / "code/historical_sources"
    source_root.mkdir(parents=True, exist_ok=True)
    records = {}
    for label, source in relevant_sources().items():
        if not source.is_file():
            raise P19Blocked("BLOCKED_SOURCE_PROVENANCE", f"Missing required source/evidence: {source}")
        record = c.file_record(source)
        record["label"] = label
        try:
            relative = source.relative_to(c.ROOT)
            destination = source_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            record["snapshot_path"] = str(destination.relative_to(c.OUT))
            record["snapshot_sha256"] = c.sha256_file(destination)
            if record["sha256"] != record["snapshot_sha256"]:
                raise P19Blocked("BLOCKED_SOURCE_PROVENANCE", f"Source copy mismatch for {label}")
        except ValueError:
            pass
        records[label] = record
    git = {"available": False, "revision": None, "reason": "project root is not a Git worktree"}
    try:
        revision = subprocess.check_output(["git", "-C", str(c.ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        git = {"available": True, "revision": revision}
    except Exception:
        pass
    manifest = {"recorded_utc": utc_now(), "git": git, "python": sys.version,
                "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "diffusers": __import__("diffusers").__version__,
                "diffusers_module_path": str(Path(__import__("diffusers").__file__).resolve()),
                "ema_class_source_path": str(Path(inspect.getsourcefile(c.EMAModel)).resolve()),
                "ema_class_source_sha256": c.sha256_file(Path(inspect.getsourcefile(c.EMAModel))),
                "sources": records,
                "P19_runtime_code": {
                    "run_p19.py": c.file_record(c.OUT / "scripts/run_p19.py"),
                    "p19_common.py": c.file_record(c.OUT / "scripts/p19_common.py"),
                    "launch_tmux.sh": c.file_record(c.OUT / "scripts/launch_tmux.sh"),
                    "pipeline_tmux.sh": c.file_record(c.OUT / "scripts/pipeline_tmux.sh"),
                }}
    atomic_json(c.OUT / "code/source_manifest.json", manifest)
    return manifest


def check_package_manifest() -> dict:
    manifest = c.read_json(PACKAGE_MANIFEST_PATH)
    files = {}
    package_dir = c.OUT / "protocol"
    for row in manifest["files"]:
        path = package_dir / row["path"]
        record = c.file_record(path, row["sha256"])
        if path.stat().st_size != row["size_bytes"] or not record["matches_expected"]:
            raise P19Blocked("BLOCKED_ASSET_IDENTITY", f"P19 package source hash mismatch: {path}")
        files[row["path"]] = record
    original_zip = package_dir / "P19_original_taskbook.zip"
    if not original_zip.is_file():
        raise P19Blocked("BLOCKED_ASSET_IDENTITY", "Original P19 package ZIP missing from output")
    return {"manifest": manifest, "files": files, "original_zip": c.file_record(original_zip)}


def verify_p10_ema_provenance(source_manifest: dict) -> dict:
    trainer = p10_trainer_path()
    launcher = c.P10 / "scripts/run_ema_full_deme.sh"
    run_config_path = c.P10_RUN / "run_config.txt"
    expected_source_manifest = c.P10_RUN / "source_sha256.txt"
    trainer_sha = c.sha256_file(trainer)
    ema_source = c.PATCHED / "diffusers/training_utils.py"
    ema_sha = c.sha256_file(ema_source)
    launcher_sha = c.sha256_file(launcher)
    run_config = run_config_path.read_text(encoding="utf-8")
    trainer_text = trainer.read_text(encoding="utf-8")
    launch_text = launcher.read_text(encoding="utf-8")
    source_listing = expected_source_manifest.read_text(encoding="utf-8")
    if f"{trainer_sha}  {trainer}" not in source_listing:
        raise P19Blocked("BLOCKED_EMA_PROVENANCE", "P10 executed source_sha256.txt does not match current P10 trainer")
    required_launch = ["--use_ema", "--full_unet_finetune", "--add_lora_layer"]
    if any(token not in launch_text for token in required_launch):
        raise P19Blocked("BLOCKED_EMA_PROVENANCE", "P10 launcher no longer enables the registered EMA/full U-Net path")
    for token in ("ema_model = EMAModel(", "decay=args.ema_max_decay", "use_ema_warmup=True",
                  "inv_gamma=args.ema_inv_gamma", "power=args.ema_power", "ema_model.step(model.parameters())"):
        if token not in trainer_text:
            raise P19Blocked("BLOCKED_EMA_PROVENANCE", f"P10 trainer does not contain expected EMA logic: {token}")
    if "ema=true" not in run_config or "--use_ema" not in (c.P10_RUN / "branch_00/command.txt").read_text(encoding="utf-8"):
        raise P19Blocked("BLOCKED_EMA_PROVENANCE", "P10 executed config/command does not prove EMA enabled")
    explicit_ema_flags = ["--ema_max_decay", "--ema_inv_gamma", "--ema_power"]
    branch_commands = {}
    for index in range(4):
        command_path = c.P10_RUN / f"branch_{index:02d}/command.txt"
        branch_command = command_path.read_text(encoding="utf-8")
        branch_commands[f"B{index}"] = {"path": str(command_path.resolve()),
                                        "sha256": c.sha256_file(command_path),
                                        "explicit_ema_overrides": [flag for flag in explicit_ema_flags if flag in branch_command]}
        if any(flag in branch_command for flag in explicit_ema_flags):
            raise P19Blocked("BLOCKED_EMA_PROVENANCE", f"P10 B{index} command unexpectedly overrides EMA defaults")
    if "teacher_forward_no_grad(teacher, noisy_images, timesteps)" not in trainer_text or \
            "F.mse_loss(model_final_features, teacher_final_features)" not in trainer_text or \
            "accelerator.backward(loss+kd_loss)" not in trainer_text:
        raise P19Blocked("BLOCKED_TEACHER_CONSISTENCY", "P10 actual trainer no longer contains the registered frozen output-consistency path")
    branch_command = (c.P10_RUN / "branch_00/command.txt").read_text(encoding="utf-8")
    command_tokens = shlex.split(branch_command.splitlines()[-1])
    def command_value(flag: str):
        try:
            return command_tokens[command_tokens.index(flag) + 1]
        except (ValueError, IndexError):
            return None
    if command_value("--prediction_type") != "epsilon" or "--kd_mid_layer" in command_tokens:
        raise P19Blocked("BLOCKED_TEACHER_CONSISTENCY", "P10 executed command is not the registered non-mid-layer epsilon consistency path")
    signature = inspect.signature(c.EMAModel.__init__)
    defaults = {name: value.default for name, value in signature.parameters.items()
                if name not in ("self", "parameters") and value.default is not inspect._empty}
    expected_defaults = {"decay": 0.9999, "min_decay": 0.0, "update_after_step": 0,
                         "use_ema_warmup": False, "inv_gamma": 1.0, "power": 2 / 3,
                         "model_cls": None, "model_config": None}
    if any(defaults.get(k) != v for k, v in expected_defaults.items()):
        raise P19Blocked("BLOCKED_EMA_PROVENANCE", f"Imported EMAModel defaults differ from reviewed source: {defaults}")
    # P10 passes decay, warmup, gamma, and power explicitly; min_decay/update_after_step are imported defaults.
    resolved = c.ema_resolved_values()
    resolved.update({
        "status": "PASS",
        "P10_launcher_path": str(launcher.resolve()), "P10_launcher_sha256": launcher_sha,
        "P10_trainer_path": str(trainer.resolve()), "P10_trainer_sha256": trainer_sha,
        "P10_run_config_path": str(run_config_path.resolve()), "P10_run_config_sha256": c.sha256_file(run_config_path),
        "P10_executed_branch0_command_path": str((c.P10_RUN / "branch_00/command.txt").resolve()),
        "P10_executed_branch0_command_sha256": c.sha256_file(c.P10_RUN / "branch_00/command.txt"),
        "P10_source_sha256_manifest_path": str(expected_source_manifest.resolve()),
        "P10_source_sha256_manifest_sha256": c.sha256_file(expected_source_manifest),
        "P10_branch_commands": branch_commands,
        "P10_base_teacher_consistency": {
            "trainer_uses_teacher_forward_no_grad": True,
            "output_loss": "F.mse_loss(model_final_features, teacher_final_features)",
            "total_loss": "loss + kd_loss", "prediction_type": command_value("--prediction_type"),
            "kd_mid_layer_flag_absent_from_executed_command": True,
            "P10_contract_helper_path": str((c.PATCHED / "deme_contracts.py").resolve()),
            "P10_contract_helper_sha256": c.sha256_file(c.PATCHED / "deme_contracts.py"),
        },
        "imported_EMAModel_source_path": str(ema_source.resolve()), "imported_EMAModel_source_sha256": ema_sha,
        "imported_EMAModel_signature_defaults": {k: str(v) for k, v in defaults.items()},
        "P10_cli_ema_defaults_verified": {"ema_max_decay": 0.9999, "ema_inv_gamma": 1.0, "ema_power": 0.75},
        "P10_EMA_step_semantics": {
            "first_successful_update_decay": c.EMAModel([torch.nn.Parameter(torch.zeros(1))], decay=0.9999,
                use_ema_warmup=True, inv_gamma=1.0, power=0.75).get_decay(1),
            "second_successful_update_decay": c.EMAModel([torch.nn.Parameter(torch.zeros(1))], decay=0.9999,
                use_ema_warmup=True, inv_gamma=1.0, power=0.75).get_decay(2),
            "step_2000_decay": c.EMAModel([torch.nn.Parameter(torch.zeros(1))], decay=0.9999,
                use_ema_warmup=True, inv_gamma=1.0, power=0.75).get_decay(2000),
        },
    })
    atomic_json(c.OUT / "protocol/resolved_ema_config.json", resolved)
    return resolved


def verify_models_cpu() -> dict:
    prereg = load_prereg()
    registry_path = c.P11 / "runs/merge_models/merge_registry.json"
    registry = c.read_json(registry_path)
    merge_entry = registry.get("ema", {}).get("0.5")
    if not merge_entry:
        raise P19Blocked("BLOCKED_ASSET_IDENTITY", "P11 merge registry has no EMA scale 0.5 entry")
    if merge_entry.get("model_sha256") != c.EXPECTED_STUDENT_SHA or \
            merge_entry.get("base_model_sha256") != c.EXPECTED_BASE_SHA or \
            merge_entry.get("branch_checkpoint_sha256") != c.EXPECTED_EXPERT_SHA or \
            merge_entry.get("weights") != [0.125, 0.125, 0.125, 0.125]:
        raise P19Blocked("BLOCKED_ASSET_IDENTITY", "P11 merge registry identity/coefficients do not match the P19 registration")
    records = {}
    student = c.student_model()
    p11_digest = c.state_digest(student)
    schema = c.state_schema(student)
    records["student"] = {
        "checkpoint": c.file_record(c.STUDENT_CKPT, c.EXPECTED_STUDENT_SHA),
        "state_values_sha256": p11_digest, "state_schema_sha256": c.sha256_json(schema),
        "state_tensors": len(schema), "projection_modules": len(student.adapter_list),
        "parameter_count": sum(p.numel() for p in student.parameters()),
        "state_dtype_counts": {str(dtype): sum(1 for _, v in student.state_dict().items() if v.dtype == dtype)
                               for dtype in set(v.dtype for v in student.state_dict().values())},
    }
    if len(schema) != 337 or len(student.adapter_list) != 9:
        raise P19Blocked("BLOCKED_ASSET_IDENTITY", "P11 Student schema differs from the P19 registration")
    del student
    base_record = c.file_record(c.BASE_CKPT, c.EXPECTED_BASE_SHA)
    if not base_record["matches_expected"]:
        raise P19Blocked("BLOCKED_ASSET_IDENTITY", "P10 base SHA mismatch")
    base = c.load_base_teacher()
    records["base_teacher"] = {
        "checkpoint": base_record, "state_values_sha256": c.state_digest(base),
        "state_schema_sha256": c.sha256_json(c.state_schema(base)),
        "state_tensors": len(base.state_dict()), "parameter_count": sum(p.numel() for p in base.parameters()),
        "frozen": all(not p.requires_grad for p in base.parameters()), "eval": not base.training,
        "construction": "P10 DDPMPipeline.from_pretrained(base, local_files_only=True).unet",
    }
    if not records["base_teacher"]["frozen"] or base.training:
        raise P19Blocked("BLOCKED_TEACHER_FREEZE", "P10 base Teacher was not frozen/eval")
    del base
    experts = []
    for index in range(4):
        expert, audit = c.load_expert(index)
        if not audit["frozen"] or not audit["eval"]:
            raise P19Blocked("BLOCKED_TEACHER_FREEZE", f"P10 B{index} is not frozen/eval")
        experts.append(audit)
        del expert
    records["expert_teachers"] = experts
    records["P11_merge_registry"] = {"path": str(registry_path.resolve()), "sha256": c.sha256_file(registry_path),
                                     "scale_0p5_entry": merge_entry}
    return records


def verify_input_stream() -> dict:
    manifest = c.read_json(c.P17_INPUT_MANIFEST_PATH)
    if manifest.get("logical_microbatches_per_run") != 8000 or manifest.get("examples_per_run") != 128000:
        raise P19Blocked("BLOCKED_INPUT_STREAM", "P17 frozen input manifest dimensions changed")
    if c.sha256_file(c.INDEX_STREAM_PATH) != manifest.get("image_index_stream_file_sha256"):
        raise P19Blocked("BLOCKED_INPUT_STREAM", "P17 image index stream file SHA mismatch")
    if c.sha256_file(c.EVENT_HASH_PATH) != manifest.get("expected_event_hashes_file_sha256"):
        raise P19Blocked("BLOCKED_INPUT_STREAM", "P17 expected event hashes file SHA mismatch")
    index_stream = torch.from_numpy(np.load(c.INDEX_STREAM_PATH, allow_pickle=False).copy()).long()
    if tuple(index_stream.shape) != (128000,):
        raise P19Blocked("BLOCKED_INPUT_STREAM", f"Unexpected image index stream shape {tuple(index_stream.shape)}")
    expected = c.read_json(c.EVENT_HASH_PATH)["event_sha256_by_microbatch"]
    if len(expected) != 8000:
        raise P19Blocked("BLOCKED_INPUT_STREAM", f"Expected 8,000 input event hashes, received {len(expected)}")
    aggregate = hashlib.sha256()
    mismatches = []
    for index in range(8000):
        _, _, _, actual = c.make_event_inputs(index_stream, index)
        aggregate.update(bytes.fromhex(actual))
        if actual != expected[index]:
            mismatches.append({"microbatch_index": index, "actual": actual, "expected": expected[index]})
    actual_aggregate = aggregate.hexdigest()
    if mismatches or actual_aggregate != c.EXPECTED_INPUT_AGGREGATE:
        raise P19Blocked("BLOCKED_INPUT_STREAM", f"P17 input stream mismatch; mismatches={len(mismatches)} aggregate={actual_aggregate}")
    return {
        "status": "PASS", "image_index_stream_path": str(c.INDEX_STREAM_PATH.resolve()),
        "image_index_stream_sha256": c.sha256_file(c.INDEX_STREAM_PATH),
        "expected_event_hashes_path": str(c.EVENT_HASH_PATH.resolve()),
        "expected_event_hashes_sha256": c.sha256_file(c.EVENT_HASH_PATH),
        "input_manifest_path": str(c.P17_INPUT_MANIFEST_PATH.resolve()),
        "input_manifest_sha256": c.sha256_file(c.P17_INPUT_MANIFEST_PATH),
        "event_count": len(expected), "examples": len(index_stream),
        "event_aggregate_sha256": actual_aggregate, "expected_aggregate_sha256": c.EXPECTED_INPUT_AGGREGATE,
        "every_event_regenerated_and_matched": True, "mismatches": mismatches,
        "A_B_event_pairing": "both arms will load this same immutable ordered stream and regenerate each event hash before use",
        "train_preprocess": "RGB32 uint8 /255 then Normalize([0.5],[0.5]) -> [-1,1], matching P10 Resize32/RandomCrop32/no flip",
    }


def test_route_boundaries() -> dict:
    values = [0, 249, 250, 499, 500, 749, 750, 999]
    actual = [next(i for i, (lo, hi) in enumerate(c.RANGES) if lo <= t < hi) for t in values]
    expected = [0, 0, 1, 1, 2, 2, 3, 3]
    if actual != expected:
        raise P19Blocked("BLOCKED_ROUTING", f"Half-open expert route boundary mismatch: {list(zip(values, actual))}")
    return {"timesteps": values, "route_indices": actual, "expected_route_indices": expected,
            "ranges": [list(pair) for pair in c.RANGES], "passed": True}


def make_optimizer(model):
    prereg = load_prereg()["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(prereg["lr"]),
                                  betas=tuple(prereg["betas"]), eps=float(prereg["eps"]),
                                  weight_decay=float(prereg["weight_decay"]))
    lr_scheduler = get_scheduler("cosine", optimizer=optimizer,
                                 num_warmup_steps=int(prereg["warmup_updates"]),
                                 num_training_steps=int(prereg["updates_each"]))
    return optimizer, lr_scheduler


def training_dataset_identity(images: torch.Tensor) -> dict:
    if tuple(images.shape) != (50000, 3, 32, 32) or images.dtype != torch.uint8:
        raise P19Blocked("BLOCKED_INPUT_STREAM", f"Unexpected training image tensor: {tuple(images.shape)} {images.dtype}")
    manifest_path = c.TRAIN_DIR / "dataset_manifest.json"
    return {"dataset_manifest_path": str(manifest_path.resolve()),
            "dataset_manifest_sha256": c.sha256_file(manifest_path),
            "pixel_tensor_shape": list(images.shape), "pixel_tensor_dtype": str(images.dtype),
            "ordered_decoded_rgb_pixel_sha256": hashlib.sha256(images.contiguous().numpy().tobytes()).hexdigest(),
            "source_image_count": 50000, "source_directory": str(c.TRAIN_DIR.resolve())}


def make_ema(model):
    values = c.read_json(c.OUT / "protocol/resolved_ema_config.json")["explicit_P10_arguments"]
    ema = c.EMAModel(model.parameters(), decay=values["decay"], use_ema_warmup=values["use_ema_warmup"],
                     inv_gamma=values["inv_gamma"], power=values["power"],
                     model_cls=UNet2DModel, model_config=model.config)
    ema.to(device=torch.device("cuda:0"))
    return ema


def set_seed(seed: int = TRAIN_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_rng() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def protocol_fingerprint() -> dict:
    preflight_path = c.OUT / "runs/preflight/preflight_status.json"
    config_path = c.OUT / "runs/preflight/formal_config.json"
    if not preflight_path.is_file() or not config_path.is_file():
        raise P19Blocked("BLOCKED_PRECHECK", "Formal training requires a completed preflight")
    if c.read_json(preflight_path).get("status") != "PASS":
        raise P19Blocked("BLOCKED_PRECHECK", "Preflight did not pass")
    config = c.read_json(config_path)
    return {"config": config, "config_hash": canonical_hash(config),
            "model_identity_hash": c.sha256_json({
                "student": c.EXPECTED_STUDENT_SHA, "base": c.EXPECTED_BASE_SHA,
                "experts": c.EXPECTED_EXPERT_SHA, "input": c.EXPECTED_INPUT_AGGREGATE})}


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(item) for item in value)
    return value


def snapshot_dirs(run_dir: Path):
    return sorted([path for path in (run_dir / "snapshots").glob("step_*") if path.is_dir()],
                  key=lambda path: int(path.name.split("_")[-1]))


def verify_snapshot(path: Path, fingerprint: dict) -> dict:
    marker_path = path / "complete.json"
    payload_path = path / "payload.pt"
    if not marker_path.is_file() or not payload_path.is_file():
        raise RuntimeError(f"Incomplete snapshot directory: {path}")
    marker = c.read_json(marker_path)
    if c.sha256_file(payload_path) != marker.get("payload_sha256"):
        raise RuntimeError(f"Snapshot payload checksum mismatch: {path}")
    if marker.get("config_hash") != fingerprint["config_hash"] or marker.get("model_identity_hash") != fingerprint["model_identity_hash"]:
        raise RuntimeError(f"Snapshot config/model identity mismatch: {path}")
    return marker


def save_snapshot(run_dir: Path, variant: str, model, ema, optimizer, lr_scheduler,
                  step: int, cursor: int, fingerprint: dict) -> dict:
    snapshots = run_dir / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    final_path = snapshots / f"step_{step:04d}"
    tmp_path = snapshots / f".step_{step:04d}.{os.getpid()}.tmp"
    if final_path.exists() or tmp_path.exists():
        raise RuntimeError(f"Refusing to overwrite existing checkpoint snapshot: {final_path}")
    tmp_path.mkdir()
    payload = {
        "variant": variant, "raw_student": to_cpu(model.state_dict()), "ema": to_cpu(ema.state_dict()),
        "optimizer": to_cpu(optimizer.state_dict()), "lr_scheduler": lr_scheduler.state_dict(),
        "completed_step": step, "input_event_cursor": cursor,
        "rng": capture_rng(), "config_hash": fingerprint["config_hash"],
        "model_identity_hash": fingerprint["model_identity_hash"],
        "teacher_state_digests": None,
    }
    payload_path = tmp_path / "payload.pt"
    with payload_path.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    marker = {"status": "COMPLETE", "variant": variant, "completed_step": step,
              "input_event_cursor": cursor, "payload_sha256": c.sha256_file(payload_path),
              "config_hash": fingerprint["config_hash"], "model_identity_hash": fingerprint["model_identity_hash"],
              "created_utc": utc_now()}
    atomic_json(tmp_path / "complete.json", marker)
    c.fsync_dir(tmp_path)
    os.replace(tmp_path, final_path)
    c.fsync_dir(snapshots)
    keep = snapshot_dirs(run_dir)
    for old in keep[:-2]:
        shutil.rmtree(old)
    c.fsync_dir(snapshots)
    return {**marker, "path": str(final_path.resolve()), "payload_path": str((final_path / "payload.pt").resolve())}


def truncate_jsonl(path: Path, keep_predicate) -> None:
    if not path.exists():
        return
    retained = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if keep_predicate(row):
            retained.append(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    atomic_text(path, "".join(line + "\n" for line in retained))


def make_training_models(variant: str, device):
    model = c.student_model().to(device)
    model.train()
    model.requires_grad_(True)
    base = c.load_base_teacher().to(device)
    experts, expert_audits = [], []
    if variant == "B":
        for i in range(4):
            expert, audit = c.load_expert(i)
            experts.append(expert.to(device))
            expert_audits.append(audit)
    return model, base, experts if variant == "B" else None, expert_audits


def config_for_preflight(batch_size: int, data_identity: dict) -> dict:
    prereg = load_prereg()
    train = prereg["training"]
    ema = c.read_json(c.OUT / "protocol/resolved_ema_config.json")
    sources = c.read_json(c.OUT / "code/source_manifest.json")
    return {
        "protocol_id": prereg["protocol_id"], "variant_order": ["A", "B"],
        "student_sha256": c.EXPECTED_STUDENT_SHA, "base_sha256": c.EXPECTED_BASE_SHA,
        "expert_sha256_by_bin": c.EXPECTED_EXPERT_SHA, "input_event_aggregate_sha256": c.EXPECTED_INPUT_AGGREGATE,
        "updates_each": int(train["updates_each"]), "optimizer": train["optimizer"],
        "lr": float(train["lr"]), "betas": train["betas"], "eps": float(train["eps"]),
        "weight_decay": float(train["weight_decay"]), "scheduler": train["scheduler"],
        "warmup_updates": int(train["warmup_updates"]), "precision": train["precision"],
        "microbatch": batch_size, "gradient_accumulation": int(train["effective_batch"]) // batch_size,
        "effective_batch": int(train["effective_batch"]), "gradient_clip_global_norm": float(train["gradient_clip_global_norm"]),
        "base_consistency_lambda": float(train["base_consistency_lambda"]),
        "expert_distillation_lambda": float(train["expert_distillation_lambda"]),
        "seed": int(train["train_seed"]), "ema_resolved_config_sha256": c.sha256_json(ema),
        "source_manifest_sha256": c.sha256_file(c.OUT / "code/source_manifest.json"),
        "event_hash_manifest_sha256": c.sha256_file(c.EVENT_HASH_PATH),
        "training_data_identity": data_identity,
        "ddpm_scheduler_config": dict(c.scheduler().config),
    }


def gradient_audit(device) -> dict:
    torch.cuda.empty_cache()
    student = c.student_model().to(device).train()
    student.requires_grad_(True)
    base = c.load_base_teacher().to(device)
    expert_models = [c.load_expert(i)[0].to(device) for i in range(4)]
    base_before = c.state_digest(base)
    expert_before = [c.state_digest(model) for model in expert_models]
    indices_stream = torch.from_numpy(np.load(c.INDEX_STREAM_PATH, allow_pickle=False).copy()).long()
    images = c.load_train_images()
    data_identity = training_dataset_identity(images)
    indices, timesteps, epsilon, event_sha = c.make_event_inputs(indices_stream, 0)
    x0 = c.prepare_clean_batch(images, indices).to(device)
    epsilon = epsilon.to(device)
    timesteps = timesteps.to(device)
    xt = c.scheduler().add_noise(x0, epsilon, timesteps)

    student.zero_grad(set_to_none=True)
    a = c.losses(student, base, None, xt, timesteps, epsilon, 0.0)
    a["total"].backward()
    grad_a = {name: parameter.grad.detach().cpu().clone() for name, parameter in student.named_parameters()}
    loss_a = float(a["total"].detach().cpu())
    student.zero_grad(set_to_none=True)
    b0 = c.losses(student, base, expert_models, xt, timesteps, epsilon, 0.0)
    b0["total"].backward()
    grad_diffs, max_grad_diff, compared = [], 0.0, 0
    for name, parameter in student.named_parameters():
        lhs = grad_a[name]
        rhs = parameter.grad.detach().cpu() if parameter.grad is not None else None
        if rhs is None:
            delta = float(lhs.abs().max().item())
        else:
            delta = float((lhs - rhs).abs().max().item())
        max_grad_diff = max(max_grad_diff, delta)
        if delta > 1e-6:
            grad_diffs.append({"parameter": name, "max_abs_gradient_difference": delta})
        compared += 1
    loss_diff = abs(loss_a - float(b0["total"].detach().cpu()))
    routed_t = torch.tensor(([0, 250, 500, 750] * 4), dtype=torch.long, device=device)
    routed_xt = c.scheduler().add_noise(x0, epsilon, routed_t)
    student.zero_grad(set_to_none=True)
    actual_b = c.losses(student, base, expert_models, routed_xt, routed_t, epsilon, 0.25)
    actual_b["expert"].backward()
    expert_grad_norm = math.sqrt(sum(float(p.grad.detach().float().square().sum().item())
                                     for p in student.parameters() if p.grad is not None))
    expert_grad_finite = all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None)
    student.zero_grad(set_to_none=True)
    full_b = c.losses(student, base, expert_models, routed_xt, routed_t, epsilon, 0.25)
    full_b_loss = float(full_b["total"].detach().cpu())
    full_b["total"].backward()
    full_b_grads = {name: p.grad.detach().cpu().clone() for name, p in student.named_parameters()}
    student.zero_grad(set_to_none=True)
    split_loss = 0.0
    for low, high in ((0, 8), (8, 16)):
        split = c.losses(student, base, expert_models, routed_xt[low:high], routed_t[low:high], epsilon[low:high], 0.25)
        split_loss += float(split["total"].detach().cpu()) / 2.0
        (split["total"] / 2.0).backward()
    split_grad_max_diff = 0.0
    split_grad_rows = []
    for name, parameter in student.named_parameters():
        diff = float((full_b_grads[name] - parameter.grad.detach().cpu()).abs().max().item())
        split_grad_max_diff = max(split_grad_max_diff, diff)
        if diff > 1e-5:
            split_grad_rows.append({"parameter": name, "max_abs_difference": diff})
    split_loss_diff = abs(full_b_loss - split_loss)
    teacher_has_grad = any(p.grad is not None for p in base.parameters()) or any(
        p.grad is not None for model in expert_models for p in model.parameters())
    schema = c.state_schema(student)
    student_digest = c.state_digest(student)
    student.eval()
    forward_generator = torch.Generator(device="cpu").manual_seed(2026111903)
    fixed_x = torch.randn((2, 3, 32, 32), generator=forward_generator).to(device)
    fixed_t = torch.tensor([0, 999], dtype=torch.long, device=device)
    with torch.no_grad():
        initial_forward = c.extract_epsilon(student(fixed_x, fixed_t))
    initial_forward_sha = hashlib.sha256(initial_forward.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    base_after = c.state_digest(base)
    expert_after = [c.state_digest(model) for model in expert_models]
    boundary = test_route_boundaries()
    result = {
        "status": "PASS" if (loss_diff <= 1e-6 and max_grad_diff <= 1e-6 and expert_grad_finite
                               and split_grad_max_diff <= 1e-5 and split_loss_diff <= 1e-5
                               and expert_grad_norm > 0 and all(count > 0 for count in actual_b["route_counts"])
                               and torch.isfinite(initial_forward).all() and not teacher_has_grad and base_before == base_after
                               and expert_before == expert_after and len(schema) == 337) else "FAIL",
        "input_event_index": 0, "input_event_sha256": event_sha,
        "training_data_identity": data_identity,
        "A_loss": loss_a, "B_lambda_zero_loss": float(b0["total"].detach().cpu()),
        "loss_abs_difference": loss_diff, "loss_tolerance": 1e-6,
        "all_trainable_parameter_gradients_compared": compared,
        "maximum_absolute_gradient_difference": max_grad_diff, "gradient_tolerance": 1e-6,
        "gradient_difference_rows_over_tolerance": grad_diffs,
        "student_state_tensors": len(schema), "student_state_schema_sha256": c.sha256_json(schema),
        "student_initial_state_digest": student_digest,
        "student_initial_forward": {"input_seed_cpu": 2026111903, "timesteps": [0, 999],
                                    "output_shape": list(initial_forward.shape),
                                    "output_finite": bool(torch.isfinite(initial_forward).all()),
                                    "output_sha256": initial_forward_sha},
        "B_lambda_0_25_expert_loss": float(actual_b["expert"].detach().cpu()),
        "B_lambda_0_25_route_counts": actual_b["route_counts"],
        "B_lambda_0_25_all_four_teachers_used": all(count > 0 for count in actual_b["route_counts"]),
        "isolated_expert_kd_student_gradient_norm": expert_grad_norm,
        "isolated_expert_kd_gradient_finite": expert_grad_finite,
        "microbatch_split_fp32_equivalence": {
            "status": "PASS" if split_grad_max_diff <= 1e-5 and split_loss_diff <= 1e-5 else "FAIL",
            "microbatch16_B_loss": full_b_loss, "microbatch8x2_B_loss": split_loss,
            "absolute_loss_difference": split_loss_diff,
            "maximum_absolute_parameter_gradient_difference": split_grad_max_diff,
            "gradient_tolerance": 1e-5, "loss_tolerance": 1e-5,
            "parameters_over_tolerance": split_grad_rows,
        },
        "teacher_gradients_absent": not teacher_has_grad,
        "base_teacher_state_digest_before_after": [base_before, base_after],
        "expert_state_digests_before": expert_before, "expert_state_digests_after": expert_after,
        "route_boundaries": boundary,
        "loss_formula": "per-sample CHW mean then batch mean; A=noise+base; B=noise+base+0.25*expert",
    }
    del student, base, expert_models, images, initial_forward, fixed_x
    torch.cuda.empty_cache()
    if result["status"] != "PASS":
        raise P19Blocked("BLOCKED_LOSS_GRADIENT", f"Loss/gradient preflight failed: {result}")
    return result


def preflight_compatibility() -> dict:
    p18_path = c.P18 / "evidence/evaluator_probe.json"
    p18 = c.read_json(p18_path)
    p11 = c.read_json(c.P11_RESULT_PATH)
    reference = c.file_record(c.REFERENCE, "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043")
    historical_noise_path = Path(p11["noise_hashes"])
    noise = c.read_json(historical_noise_path)["noise_sha256_by_batch"]
    if p18.get("status") != "PASS" or p18.get("forward_comparison", {}).get("max_abs_epsilon_difference") != 0.0:
        raise P19Blocked("BLOCKED_FID_COMPATIBILITY", "Existing P18 fixed evaluator probe is not an exact P11/P17 match")
    if not p18.get("scheduler_comparison", {}).get("P11_vs_P17_generated_pngs_exact"):
        raise P19Blocked("BLOCKED_FID_COMPATIBILITY", "P18 fixed P50 image batches do not match")
    if p18.get("hard_limits", {}).get("FID_calls") != 0:
        raise P19Blocked("BLOCKED_FID_COMPATIBILITY", "P18 evaluator probe unexpectedly contains a FID call")
    if len(noise) != FID_BATCHES or p11.get("fid_reference_sha256") != reference["sha256"]:
        raise P19Blocked("BLOCKED_FID_COMPATIBILITY", "Historical P11 P50 bank or reference mismatch")
    return {
        "status": "PASS", "reused_read_only_P18_probe": c.file_record(p18_path),
        "P18_probe_status": p18["status"], "fixed_forward_max_abs_difference": 0.0,
        "two_fixed_batch_pngs_match": True, "P50_noise_seed_rule": "20261024 + batch_index",
        "historical_P11_noise_hash_file": c.file_record(historical_noise_path),
        "historical_noise_batch_count": len(noise), "P11_historical_FID_result": c.file_record(c.P11_RESULT_PATH),
        "P50_reference": reference, "P50_protocol": "leading 50-step DDIM eta=0, batch 16, FID-50K",
        "new_FID_calls_during_preflight": 0,
    }


def preflight() -> None:
    prior_status = c.OUT / "runs/preflight/preflight_status.json"
    if prior_status.is_file() and c.read_json(prior_status).get("status") == "PASS":
        prior = c.read_json(prior_status)
        check_package_manifest()
        source_manifest = c.read_json(c.OUT / "code/source_manifest.json")
        mismatches = []
        for record in source_manifest["sources"].values():
            path = Path(record["path"])
            if not path.is_file() or c.sha256_file(path) != record["sha256"]:
                mismatches.append(str(path))
        for name, record in source_manifest["P19_runtime_code"].items():
            path = c.OUT / "scripts" / name
            if not path.is_file() or c.sha256_file(path) != record["sha256"]:
                mismatches.append(str(path))
        expected_assets = [(c.STUDENT_CKPT, c.EXPECTED_STUDENT_SHA), (c.BASE_CKPT, c.EXPECTED_BASE_SHA)] + [
            (c.expert_checkpoint(i), c.EXPECTED_EXPERT_SHA[i]) for i in range(4)]
        for path, expected in expected_assets:
            if not path.is_file() or c.sha256_file(path) != expected:
                mismatches.append(str(path))
        stream = verify_input_stream()
        gpu = c.validate_gpu(min_free_mib=3000)
        if mismatches or c.sha256_file(c.OUT / "protocol/resolved_ema_config.json") != prior["ema_resolved_config_sha256"]:
            raise P19Blocked("BLOCKED_SOURCE_PROVENANCE", f"Preflight resume audit found changed frozen sources/assets: {mismatches}")
        fingerprint = protocol_fingerprint()
        if fingerprint["config_hash"] != prior["formal_config_hash"]:
            raise P19Blocked("BLOCKED_PROTOCOL", "Frozen P19 formal config hash changed since the original passing preflight")
        print(json.dumps({"status": "PASS", "revalidated_existing_preflight": True,
                          "event_aggregate_sha256": stream["event_aggregate_sha256"],
                          "authorized_gpu": gpu, "formal_config_hash": fingerprint["config_hash"]}, indent=2), flush=True)
        return
    partial_paths = {
        "asset_identity": c.OUT / "runs/preflight/asset_identity.json",
        "input_stream": c.OUT / "runs/preflight/input_stream_audit.json",
        "fid_compatibility": c.OUT / "runs/preflight/fid_compatibility.json",
        "protocol_diff": c.OUT / "runs/preflight/protocol_diff.json",
        "gradient": c.OUT / "runs/preflight/loss_and_gradient_audit.json",
        "smoke": c.OUT / "runs/preflight/smoke.json",
        "formal_config": c.OUT / "runs/preflight/formal_config.json",
        "source_manifest": c.OUT / "code/source_manifest.json",
        "ema_config": c.OUT / "protocol/resolved_ema_config.json",
    }
    partial_runtime_current = False
    if all(path.is_file() for path in partial_paths.values()):
        partial_manifest = c.read_json(partial_paths["source_manifest"])
        partial_runtime_current = all(
            (c.OUT / "scripts" / name).is_file()
            and c.sha256_file(c.OUT / "scripts" / name) == record["sha256"]
            for name, record in partial_manifest.get("P19_runtime_code", {}).items())
    if not prior_status.exists() and all(path.is_file() for path in partial_paths.values()) and partial_runtime_current:
        package = check_package_manifest()
        source_manifest = c.read_json(partial_paths["source_manifest"])
        mismatches = []
        for record in source_manifest["sources"].values():
            path = Path(record["path"])
            if not path.is_file() or c.sha256_file(path) != record["sha256"]:
                mismatches.append(str(path))
        for name, record in source_manifest["P19_runtime_code"].items():
            path = c.OUT / "scripts" / name
            if not path.is_file() or c.sha256_file(path) != record["sha256"]:
                mismatches.append(str(path))
        assets = [(c.STUDENT_CKPT, c.EXPECTED_STUDENT_SHA), (c.BASE_CKPT, c.EXPECTED_BASE_SHA)] + [
            (c.expert_checkpoint(i), c.EXPECTED_EXPERT_SHA[i]) for i in range(4)]
        for path, expected in assets:
            if not path.is_file() or c.sha256_file(path) != expected:
                mismatches.append(str(path))
        grad = c.read_json(partial_paths["gradient"])
        smoke = c.read_json(partial_paths["smoke"])
        compat = c.read_json(partial_paths["fid_compatibility"])
        protocol_diff = c.read_json(partial_paths["protocol_diff"])
        formal_config = c.read_json(partial_paths["formal_config"])
        ema_config = c.read_json(partial_paths["ema_config"])
        if grad.get("status") != "PASS" or smoke.get("status") != "PASS" or compat.get("status") != "PASS" or protocol_diff.get("status") != "PASS":
            raise P19Blocked("BLOCKED_PRECHECK", "Partial preflight artifacts do not all report PASS")
        if formal_config.get("source_manifest_sha256") != c.sha256_file(partial_paths["source_manifest"]) or \
                formal_config.get("ema_resolved_config_sha256") != c.sha256_json(ema_config) or \
                formal_config.get("training_data_identity") != grad.get("training_data_identity"):
            mismatches.append("partial preflight config/source/data identity mismatch")
        if mismatches:
            raise P19Blocked("BLOCKED_SOURCE_PROVENANCE", f"Partial preflight recovery source mismatch: {mismatches}")
        stream = verify_input_stream()
        compat_now = preflight_compatibility()
        gpu = c.validate_gpu(min_free_mib=3500)
        current_data = training_dataset_identity(c.load_train_images())
        if current_data != grad.get("training_data_identity"):
            raise P19Blocked("BLOCKED_INPUT_STREAM", "Training dataset changed since the interrupted preflight")
        if compat_now.get("status") != "PASS":
            raise P19Blocked("BLOCKED_FID_COMPATIBILITY", "Fixed P50 evaluator probe no longer passes")
        if any(path.is_file() for directory in (c.OUT / "runs/training", c.OUT / "runs/evaluation")
               for path in directory.rglob("*")):
            raise P19Blocked("STOPPED_TECHNICAL", "Formal training/evaluation artifacts exist during preflight-only recovery")
        formal_hash = canonical_hash(formal_config)
        recovered_status = {
            "status": "PASS", "completed_utc": utc_now(), "recovered_partial_preflight": True,
            "recovery_audit_path": str((c.OUT / "evidence/recovery_audit.json").resolve()),
            "authorized_gpu": gpu, "package_manifest_sha256": c.sha256_file(PACKAGE_MANIFEST_PATH),
            "source_manifest_sha256": c.sha256_file(partial_paths["source_manifest"]),
            "ema_resolved_config_sha256": c.sha256_file(partial_paths["ema_config"]),
            "asset_identity": "PASS", "input_stream": "PASS", "loss_gradient": "PASS",
            "smoke": "PASS", "fid_compatibility": "PASS", "formal_config_hash": formal_hash,
            "formal_updates": 2000, "formal_optimizer_updates_completed_before_recovery": 0,
            "new_fid_calls_completed_before_recovery": 0,
        }
        atomic_json(partial_paths["preflight_status"] if "preflight_status" in partial_paths else c.OUT / "runs/preflight/preflight_status.json", recovered_status)
        stage_record("preflight", "PASS", **recovered_status)
        root_status("PREFLIGHT_PASS", "preflight_recovered", formal_config_hash=formal_hash)
        print(json.dumps(recovered_status, ensure_ascii=False, indent=2), flush=True)
        return
    stage_record("preflight", "RUNNING")
    root_status("RUNNING", "preflight")
    package = check_package_manifest()
    if c.OUT.exists() and shutil.disk_usage(c.OUT).free < 10 * 1024**3:
        raise P19Blocked("BLOCKED_RESOURCE", "Less than 10 GiB free before training and two final evaluations")
    gpu = c.validate_gpu(min_free_mib=3500)
    source_manifest = snapshot_sources()
    ema_audit = verify_p10_ema_provenance(source_manifest)
    assets = verify_models_cpu()
    stream = verify_input_stream()
    if load_prereg()["training"]["updates_each"] != 2000:
        raise P19Blocked("BLOCKED_PROTOCOL", "Frozen optimizer update count changed")
    compat = preflight_compatibility()
    boundary = test_route_boundaries()
    atomic_json(c.OUT / "runs/preflight/asset_identity.json", {
        "status": "PASS", "verified_utc": utc_now(), "models": assets,
        "package": package, "p10_ema": ema_audit,
        "P11_merge_registry": c.file_record(c.P11 / "runs/merge_models/merge_registry.json"),
    })
    atomic_json(c.OUT / "runs/preflight/input_stream_audit.json", stream)
    atomic_json(c.OUT / "runs/preflight/fid_compatibility.json", compat)
    atomic_json(c.OUT / "runs/preflight/routing_boundaries.json", boundary)
    student_state_sha = assets["student"]["state_values_sha256"]
    p10_config = {}
    for line in (c.P10_RUN / "run_config.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            p10_config[key.strip()] = value.strip()
    p10_command_tokens = shlex.split(
        (c.P10_RUN / "branch_00/command.txt").read_text(encoding="utf-8").splitlines()[-1])
    try:
        p10_lr = float(p10_command_tokens[p10_command_tokens.index("--learning_rate") + 1])
    except (ValueError, IndexError):
        raise P19Blocked("BLOCKED_EMA_PROVENANCE", "Cannot parse P10 executed learning rate")
    protocol_diff = {
        "status": "PASS", "scope": "P19 matched stability-conditioned A/B; not a causal test of individual P17 differences",
        "P10": {"training_objective": "epsilon MSE + 1.0 * frozen base Teacher epsilon MSE (kd_mid_layer false)",
                "ema": "enabled, resolved from actual P10 source/CLI", "clip": "global norm 1.0 in actual trainer",
                "timestep": "P10 expert-local bins with mirrored timestep construction",
                "learning_rate": p10_lr,
                "run_config": p10_config,
                "entry": str(p10_trainer_path()),
                "endpoint": "P10 EMA expert checkpoints"},
        "P17": {"training_objective": "A=epsilon MSE; B=epsilon MSE + 0.25 routed expert KD", "ema": "disabled",
                "clip": "disabled", "timestep": "frozen global P17 stream", "learning_rate": 2e-5,
                "entry": str(c.P17 / "scripts/train_p17.py"), "endpoint": "raw Student"},
        "P19": {"training_objective": "A=noise+P10-base consistency; B=A+0.25 routed expert KD",
                "ema": ema_audit["explicit_P10_arguments"], "clip": 1.0, "timestep": "same frozen global P17 stream",
                "learning_rate": 2e-6, "entry": str(c.OUT / "scripts/run_p19.py"),
                "endpoint": "step-2000 EMA shadow", "only_A_B_difference": "expert KD term"},
        "P19_is_not_a_P17_root_cause_experiment": True,
    }
    atomic_json(c.OUT / "runs/preflight/protocol_diff.json", protocol_diff)
    grad = gradient_audit(torch.device("cuda:0"))
    atomic_json(c.OUT / "runs/preflight/loss_and_gradient_audit.json", grad)
    identity_record = c.read_json(c.OUT / "runs/preflight/asset_identity.json")
    identity_record["initial_student_forward"] = grad["student_initial_forward"]
    atomic_json(c.OUT / "runs/preflight/asset_identity.json", identity_record)

    # Smoke on the actual worst case: all four frozen experts, base Teacher, Student,
    # EMA shadows and AdamW state on the authorized GPU. These updates are isolated.
    smoke = run_smoke(gpu, grad)
    atomic_json(c.OUT / "runs/preflight/smoke.json", smoke)
    # Persist the exact training configuration only after the full preflight passes.
    selected_batch = smoke["microbatch"]
    formal_config = config_for_preflight(selected_batch, grad["training_data_identity"])
    atomic_json(c.OUT / "runs/preflight/formal_config.json", formal_config)
    formal_config_hash = canonical_hash(formal_config)
    preflight_payload = {
        "status": "PASS", "completed_utc": utc_now(), "authorized_gpu": gpu,
        "package_manifest_sha256": c.sha256_file(PACKAGE_MANIFEST_PATH),
        "source_manifest_sha256": c.sha256_file(c.OUT / "code/source_manifest.json"),
        "ema_resolved_config_sha256": c.sha256_file(c.OUT / "protocol/resolved_ema_config.json"),
        "asset_identity": "PASS", "input_stream": "PASS", "loss_gradient": "PASS",
        "smoke": smoke["status"], "fid_compatibility": "PASS",
        "formal_config_hash": formal_config_hash, "student_initial_state_digest": student_state_sha,
        "formal_updates": 2000, "fid_calls": 0,
    }
    atomic_json(c.OUT / "runs/preflight/preflight_status.json", preflight_payload)
    stage_record("preflight", "PASS", **preflight_payload)
    root_status("PREFLIGHT_PASS", "preflight", formal_config_hash=formal_config_hash)
    print(json.dumps(preflight_payload, ensure_ascii=False, indent=2), flush=True)


def smoke_variant(variant: str, microbatch: int, images: torch.Tensor, index_stream: torch.Tensor) -> dict:
    device = torch.device("cuda:0")
    model, base, experts, _ = make_training_models(variant, device)
    initial_state_digest = c.state_digest(model)
    ema = make_ema(model)
    if len(ema.shadow_params) != len(list(model.parameters())):
        raise RuntimeError("Smoke EMA does not track every trainable Student parameter")
    shadow_start_equal = all(torch.equal(shadow, parameter.detach())
                             for shadow, parameter in zip(ema.shadow_params, model.parameters()))
    if not shadow_start_equal:
        raise RuntimeError("Smoke EMA step-0 shadow differs from the initial Student")
    base_before = c.state_digest(base)
    experts_before = [c.state_digest(teacher) for teacher in (experts or [])]
    optimizer, lr_scheduler = make_optimizer(model)
    beta_scheduler = c.scheduler()
    accum = 64 // microbatch
    chunk_size = microbatch
    chunk_count = 16 // chunk_size
    if accum % chunk_count:
        raise RuntimeError("Smoke accumulation does not preserve the effective batch")

    # Explicit all-bin batch proves every expert branch can be exercised in one 16-image input.
    indices = torch.arange(16, dtype=torch.long)
    clean = c.prepare_clean_batch(images, indices).to(device)
    eps_gen = torch.Generator(device="cpu").manual_seed(2026111999)
    eps = torch.randn((16, 3, 32, 32), generator=eps_gen).to(device)
    timesteps = torch.tensor(([0, 250, 500, 750] * 4), dtype=torch.long, device=device)
    all_bin_route_counts = [0, 0, 0, 0]
    all_bin_loss_finite = True
    if microbatch == 16:
        noisy = beta_scheduler.add_noise(clean, eps, timesteps)
        all_bin = c.losses(model, base, experts, noisy, timesteps, eps, 0.25 if variant == "B" else 0.0)
        all_bin_route_counts = list(all_bin["route_counts"])
        all_bin_loss_finite = bool(torch.isfinite(all_bin["total"]).item())
        if variant == "B" and not all(count > 0 for count in all_bin_route_counts):
            raise RuntimeError(f"Smoke 16-image batch did not reach all four experts: {all_bin_route_counts}")
        all_bin["total"].backward()
    else:
        # In the preregistered OOM fallback, preserve the same 16-example event as
        # two ordered 8-example forwards with exact sample weighting.
        all_bin_total = 0.0
        for chunk in range(chunk_count):
            low = chunk * microbatch
            high = low + microbatch
            noisy = beta_scheduler.add_noise(clean[low:high], eps[low:high], timesteps[low:high])
            part = c.losses(model, base, experts, noisy, timesteps[low:high], eps[low:high],
                            0.25 if variant == "B" else 0.0)
            all_bin_loss_finite = all_bin_loss_finite and bool(torch.isfinite(part["total"]).item())
            all_bin_total += float(part["total"].detach().cpu()) / chunk_count
            all_bin_route_counts = [a + b for a, b in zip(all_bin_route_counts, part["route_counts"])]
            (part["total"] / chunk_count).backward()
        if variant == "B" and not all(count > 0 for count in all_bin_route_counts):
            raise RuntimeError(f"Fallback 16-image logical event did not reach all experts: {all_bin_route_counts}")
        all_bin_loss_finite = all_bin_loss_finite and math.isfinite(all_bin_total)
    if not all_bin_loss_finite:
        raise RuntimeError(f"Non-finite loss in all-bin logical 16-image {variant} smoke")
    if not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None):
        raise RuntimeError(f"Non-finite gradient in all-bin {variant} smoke")
    model.zero_grad(set_to_none=True)
    del noisy, clean, eps, timesteps
    if microbatch == 16:
        del all_bin

    update_rows = []
    for step in range(1, 4):
        optimizer.zero_grad(set_to_none=True)
        metric_totals = {"noise": 0.0, "base": 0.0, "expert": 0.0, "total": 0.0}
        counts = [0, 0, 0, 0]
        event_cursor = (step - 1) * accum
        for accumulation_index in range(accum):
            event_index = event_cursor + accumulation_index
            sample_ids, t_cpu, eps_cpu, event_hash = c.make_event_inputs(index_stream, event_index)
            if not event_hash:
                raise RuntimeError("Smoke generated empty input event hash")
            for sub_batch in range(chunk_count):
                low = sub_batch * chunk_size
                high = low + chunk_size
                x0 = c.prepare_clean_batch(images, sample_ids[low:high]).to(device)
                t = t_cpu[low:high].to(device)
                e = eps_cpu[low:high].to(device)
                xt = beta_scheduler.add_noise(x0, e, t)
                parts = c.losses(model, base, experts, xt, t, e, 0.25 if variant == "B" else 0.0)
                (parts["total"] / accum / chunk_count).backward()
                for key in metric_totals:
                    metric_totals[key] += float(parts[key].detach().cpu()) / accum
                counts = [a + b for a, b in zip(counts, parts["route_counts"])]
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm in {variant} smoke")
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        ema_decay = float(ema.get_decay(ema.optimization_step + 1))
        ema.step(model.parameters())
        update_rows.append({"step": step, "grad_norm_pre_clip": float(grad_norm.detach().cpu()),
                            "ema_decay_used": ema_decay, "losses": metric_totals,
                            "expert_route_counts": counts, "learning_rate_after_step": optimizer.param_groups[0]["lr"]})
    teacher_unchanged = base is not None and not any(p.requires_grad or p.grad is not None for p in base.parameters())
    if experts is not None:
        teacher_unchanged = teacher_unchanged and all(
            not p.requires_grad and p.grad is None for teacher in experts for p in teacher.parameters())
    else:
        teacher_unchanged = teacher_unchanged and all(not p.requires_grad and p.grad is None for p in base.parameters())
    shadow_diff = max(float((shadow - parameter.detach()).abs().max().item())
                      for shadow, parameter in zip(ema.shadow_params, model.parameters()))
    base_after = c.state_digest(base)
    experts_after = [c.state_digest(teacher) for teacher in (experts or [])]
    teacher_unchanged = teacher_unchanged and base_before == base_after and experts_before == experts_after
    if not teacher_unchanged or shadow_diff <= 0:
        raise RuntimeError(f"Smoke teacher/EMA check failed for {variant}")
    result = {"variant": variant, "microbatch": microbatch, "accumulation": accum,
              "effective_batch": microbatch * accum, "steps": len(update_rows), "updates_are_isolated": True,
              "initial_state_digest": initial_state_digest,
              "EMA_parameter_count": len(ema.shadow_params), "EMA_initial_shadow_equal": shadow_start_equal,
              "EMA_max_abs_shadow_raw_after_three_updates": shadow_diff, "teacher_frozen_no_grad": teacher_unchanged,
              "teacher_state_digests_before_after": {"base": [base_before, base_after],
                                                      "experts": [experts_before, experts_after]},
              "all_bin_16_input_route_counts": all_bin_route_counts, "all_bin_16_input_finite_loss": all_bin_loss_finite,
              "updates": update_rows, "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
              "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2}
    del model, base, experts, ema, optimizer, lr_scheduler, beta_scheduler
    torch.cuda.empty_cache()
    return result


def run_smoke(gpu_before: dict, gradient_probe: dict) -> dict:
    index_stream = torch.from_numpy(np.load(c.INDEX_STREAM_PATH, allow_pickle=False).copy()).long()
    images = c.load_train_images()
    preferred_batch = TRAIN_BATCH
    fallback_reason = None
    variants = ["A", "B"]
    outputs = {}
    torch.cuda.reset_peak_memory_stats()
    try:
        for variant in variants:
            outputs[variant] = smoke_variant(variant, TRAIN_BATCH, images, index_stream)
    except RuntimeError as exc:
        if not (isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()):
            raise
        torch.cuda.empty_cache()
        fallback_reason = f"microbatch-16 preformal OOM: {type(exc).__name__}: {exc}"
        outputs = {}
        preferred_batch = FALLBACK_BATCH
        for variant in variants:
            outputs[variant] = smoke_variant(variant, FALLBACK_BATCH, images, index_stream)
    if not torch.cuda.is_available():
        raise P19Blocked("BLOCKED_RESOURCE", "Authorized GPU disappeared during smoke")
    gpu_after = c.gpu_status()
    if gpu_after["uuid"] != c.GPU_UUID:
        raise P19Blocked("BLOCKED_RESOURCE", f"Smoke used an unexpected GPU: {gpu_after}")
    result = {
        "status": "PASS", "microbatch": preferred_batch,
        "gradient_accumulation": 64 // preferred_batch, "effective_batch": 64,
        "fallback_used": preferred_batch != TRAIN_BATCH, "fallback_reason": fallback_reason,
        "fallback_event_semantics": "each frozen 16-example P17 event is split into ordered halves; loss is divided by chunk_count*accumulation",
        "fallback_fp32_equivalence": gradient_probe["microbatch_split_fp32_equivalence"],
        "gpu_before": gpu_before, "gpu_after": gpu_after,
        "peak_cuda_allocated_mib": max(row["peak_cuda_allocated_mib"] for row in outputs.values()),
        "peak_cuda_reserved_mib": max(row["peak_cuda_reserved_mib"] for row in outputs.values()),
        "variants": outputs,
    }
    del images, index_stream
    return result


def load_resume_state(run_dir: Path, fingerprint: dict):
    dirs = snapshot_dirs(run_dir)
    if not dirs:
        evidence = [path for path in run_dir.iterdir() if path.name not in ("stage_status.json",)] if run_dir.exists() else []
        if evidence:
            raise P19Blocked("STOPPED_TECHNICAL", f"Training artifacts exist but no complete snapshot is available: {run_dir}")
        return None
    directory = dirs[-1]
    try:
        marker = verify_snapshot(directory, fingerprint)
        payload = torch.load(directory / "payload.pt", map_location="cpu")
        if payload.get("completed_step") != marker.get("completed_step"):
            raise RuntimeError("Snapshot step mismatch")
        if payload.get("input_event_cursor") != payload.get("completed_step") * 4:
            raise RuntimeError("Snapshot input-event cursor mismatch")
        return directory, marker, payload
    except Exception as exc:
        raise P19Blocked("STOPPED_TECHNICAL", f"Newest complete snapshot failed verification; preserving state: {type(exc).__name__}: {exc}")


def train(variant: str, resume_auto: bool) -> None:
    if variant not in ("A", "B"):
        raise ValueError(variant)
    if not resume_auto:
        raise P19Blocked("BLOCKED_PROTOCOL", "Training requires --resume-auto to enforce same-run recovery policy")
    fingerprint = protocol_fingerprint()
    config = fingerprint["config"]
    run_dir = c.OUT / f"runs/training/{variant}"
    run_dir.mkdir(parents=True, exist_ok=True)
    completed_summary_path = run_dir / "training_summary.json"
    if completed_summary_path.is_file():
        completed_summary = c.read_json(completed_summary_path)
        if completed_summary.get("status") != "COMPLETE" or completed_summary.get("optimizer_updates") != 2000:
            raise P19Blocked("STOPPED_TECHNICAL", f"Existing {variant} training summary is not a complete 2,000-update result")
        final = completed_summary["final_checkpoint"]["ema_checkpoint"]
        if c.sha256_file(Path(final["path"])) != final["sha256"]:
            raise P19Blocked("STOPPED_TECHNICAL", f"Existing {variant} final EMA endpoint SHA mismatch")
        verified = verify_training_arm(variant, c.read_json(c.EVENT_HASH_PATH)["event_sha256_by_microbatch"])
        stage_record(f"training/{variant}", "COMPLETE", optimizer_updates=verified["updates"], resumed_existing_complete=True)
        root_status("RUNNING", f"training_{variant}_complete", completed_updates=verified["updates"], variant=variant)
        print(f"{variant} already has a verified complete 2,000-update result; continuing the fixed pipeline.", flush=True)
        return
    log_path = run_dir / "update_log.jsonl"
    event_log_path = run_dir / "input_events.jsonl"
    stage_record(f"training/{variant}", "RUNNING", completed_updates=0)
    root_status("RUNNING", f"training_{variant}", completed_updates=0, variant=variant)

    gpu = c.validate_gpu(min_free_mib=3000)
    device = torch.device("cuda:0")
    model, base, experts, expert_audits = make_training_models(variant, device)
    start_digest = c.state_digest(model)
    expected_start = c.read_json(c.OUT / "runs/preflight/loss_and_gradient_audit.json")["student_initial_state_digest"]
    if start_digest != expected_start:
        raise P19Blocked("BLOCKED_ASSET_IDENTITY", f"{variant} initial Student state differs from preflight")
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise P19Blocked("BLOCKED_TRAINABLE_SCOPE", f"{variant} Student does not train every U-Net/Projection parameter")
    ema = make_ema(model)
    if not all(torch.equal(shadow, parameter.detach()) for shadow, parameter in zip(ema.shadow_params, model.parameters())):
        raise P19Blocked("BLOCKED_EMA", f"{variant} initial EMA shadow differs from Student")
    optimizer, lr_scheduler = make_optimizer(model)
    beta_scheduler = c.scheduler()
    scheduler_hash = c.sha256_json(dict(beta_scheduler.config))
    train_images = c.load_train_images()
    data_identity = training_dataset_identity(train_images)
    registered_data = c.read_json(c.OUT / "runs/preflight/loss_and_gradient_audit.json")["training_data_identity"]
    if data_identity != registered_data:
        raise P19Blocked("BLOCKED_INPUT_STREAM", f"{variant} decoded training inputs differ from preflight identity")
    index_stream = torch.from_numpy(np.load(c.INDEX_STREAM_PATH, allow_pickle=False).copy()).long()
    expected_events = c.read_json(c.EVENT_HASH_PATH)["event_sha256_by_microbatch"]
    microbatch = int(config["microbatch"])
    accum = 64 // microbatch
    chunks_per_event = 16 // microbatch
    if accum != int(config["gradient_accumulation"]) or accum * microbatch != 64:
        raise P19Blocked("BLOCKED_PROTOCOL", "Training microbatch/accumulation differs from frozen formal config")
    resume = load_resume_state(run_dir, fingerprint)
    replay_record = None
    if resume is not None and os.environ.get("P19_APPROVED_RESUME") != "YES":
        raise P19Blocked("STOPPED_TECHNICAL", f"{variant} checkpoint resume requires P19_APPROVED_RESUME=YES")
    if resume is None:
        if log_path.exists() or event_log_path.exists():
            if log_path.stat().st_size or event_log_path.stat().st_size:
                raise P19Blocked("STOPPED_TECHNICAL", f"Uncheckpointed training logs found; refusing a fresh run: {run_dir}")
        set_seed(TRAIN_SEED)
        completed = 0
        cursor = 0
    else:
        directory, marker, payload = resume
        if payload.get("variant") != variant or payload.get("config_hash") != fingerprint["config_hash"]:
            raise P19Blocked("STOPPED_TECHNICAL", "Verified snapshot is for a different variant/configuration")
        model.load_state_dict(payload["raw_student"], strict=True)
        ema.load_state_dict(payload["ema"])
        ema.to(device=device)
        optimizer.load_state_dict(payload["optimizer"])
        lr_scheduler.load_state_dict(payload["lr_scheduler"])
        completed = int(payload["completed_step"])
        cursor = int(payload["input_event_cursor"])
        if ema.optimization_step != completed:
            raise P19Blocked("STOPPED_TECHNICAL", f"Restored EMA step {ema.optimization_step} != optimizer update {completed}")
        truncate_jsonl(log_path, lambda row: int(row.get("step", 0)) <= completed)
        truncate_jsonl(event_log_path, lambda row: int(row.get("event_index", -1)) < cursor)
        restore_rng(payload["rng"])
        replay_record = {"resumed_from": str(directory.resolve()), "resumed_step": completed,
                         "input_event_cursor": cursor, "snapshot_sha256": marker["payload_sha256"],
                         "approved_resume_env": os.environ.get("P19_APPROVED_RESUME") == "YES"}
        append_jsonl(run_dir / "resume_audit.jsonl", {"recorded_utc": utc_now(), **replay_record})
        registry_path = run_dir / "checkpoint_registry.jsonl"
        registry_rows = [json.loads(line) for line in registry_path.read_text(encoding="utf-8").splitlines()
                         if line.strip()] if registry_path.is_file() else []
        if not any(int(row.get("completed_step", -1)) == completed for row in registry_rows):
            recovered = {**marker, "path": str(directory.resolve()),
                         "payload_path": str((directory / "payload.pt").resolve())}
            append_jsonl(registry_path, recovered)
    if cursor != completed * 4 or completed > 2000:
        raise P19Blocked("STOPPED_TECHNICAL", f"Invalid restored cursor/step: {cursor}/{completed}")
    append_jsonl(run_dir / "run_identity.jsonl", {
        "variant": variant, "started_utc": utc_now(), "initial_student_sha256": c.EXPECTED_STUDENT_SHA,
        "initial_state_digest": start_digest, "config_hash": fingerprint["config_hash"],
        "model_identity_hash": fingerprint["model_identity_hash"], "microbatch": microbatch,
        "gradient_accumulation": accum, "teacher_experts_loaded": len(experts or []),
        "optimizer_updates_target": 2000, "resume": replay_record, "gpu": gpu,
        "ddpm_scheduler_config_sha256": scheduler_hash,
        "training_data_identity": data_identity,
    })
    atomic_json(run_dir / "teacher_identity.json", {
        "base_teacher_sha256": c.EXPECTED_BASE_SHA,
        "expert_sha256_by_bin": c.EXPECTED_EXPERT_SHA if variant == "B" else [],
        "experts": expert_audits, "base_frozen": all(not p.requires_grad for p in base.parameters()),
        "base_state_digest_at_start": c.state_digest(base),
    })
    teacher_digest_at_start = {"base": c.state_digest(base),
                               "experts": [c.state_digest(model_) for model_ in (experts or [])]}
    start_perf = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    while completed < 2000:
        step = completed + 1
        optimizer.zero_grad(set_to_none=True)
        sums = {"noise": 0.0, "base": 0.0, "expert": 0.0, "total": 0.0}
        route_counts = [0, 0, 0, 0]
        step_events = []
        for _ in range(4):
            event_index = cursor
            if event_index >= 8000:
                raise P19Blocked("BLOCKED_INPUT_STREAM", "Training exhausted the fixed 8,000-event input stream")
            sample_ids, t_cpu, eps_cpu, event_sha = c.make_event_inputs(index_stream, event_index)
            if event_sha != expected_events[event_index]:
                raise P19Blocked("BLOCKED_INPUT_STREAM", f"{variant} event hash mismatch at index {event_index}")
            append_jsonl(event_log_path, {"variant": variant, "event_index": event_index,
                                          "event_sha256": event_sha, "aggregate_sha256": c.EXPECTED_INPUT_AGGREGATE})
            step_events.append(event_index)
            for chunk in range(chunks_per_event):
                low = chunk * microbatch
                high = low + microbatch
                x0 = c.prepare_clean_batch(train_images, sample_ids[low:high]).to(device)
                timesteps = t_cpu[low:high].to(device)
                epsilon = eps_cpu[low:high].to(device)
                noisy = beta_scheduler.add_noise(x0, epsilon, timesteps)
                loss_parts = c.losses(model, base, experts, noisy, timesteps, epsilon,
                                      0.25 if variant == "B" else 0.0)
                if not torch.isfinite(loss_parts["total"]):
                    raise P19Blocked("STOPPED_TECHNICAL", f"Non-finite loss in {variant} step {step}")
                (loss_parts["total"] / (4 * chunks_per_event)).backward()
                for key in sums:
                    sums[key] += float(loss_parts[key].detach().cpu()) / (4 * chunks_per_event)
                route_counts = [a + b for a, b in zip(route_counts, loss_parts["route_counts"])]
            cursor += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise P19Blocked("STOPPED_TECHNICAL", f"Non-finite gradient norm in {variant} step {step}")
        clipped = float(grad_norm.detach().cpu()) > 1.0
        lr_before = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        ema_decay = float(ema.get_decay(ema.optimization_step + 1))
        ema.step(model.parameters())
        completed = step
        row = {"variant": variant, "step": step, "lr_used": lr_before,
               "lr_after_step": float(optimizer.param_groups[0]["lr"]),
               "L_noise": sums["noise"], "L_base": sums["base"], "L_exp": sums["expert"],
               "L_total": sums["total"], "grad_norm_pre_clip": float(grad_norm.detach().cpu()),
               "clipped": clipped, "EMA_decay_used": ema_decay,
               "base_route_count": 64, "expert_route_counts": route_counts,
               "input_event_range": [step_events[0], step_events[-1] + 1],
               "input_event_sha256_concat": hashlib.sha256(b"".join(bytes.fromhex(expected_events[i]) for i in step_events)).hexdigest(),
               "wall_seconds": time.perf_counter() - start_perf, "cuda_allocated_mib": torch.cuda.memory_allocated() / 1024**2}
        append_jsonl(log_path, row)
        if completed % 50 == 0:
            write_heartbeat(f"training_{variant}", variant=variant, step=completed,
                            input_event_cursor=cursor, loss=row["L_total"], gpu=c.gpu_status())
        if completed % 500 == 0:
            snap = save_snapshot(run_dir, variant, model, ema, optimizer, lr_scheduler,
                                 completed, cursor, fingerprint)
            append_jsonl(run_dir / "checkpoint_registry.jsonl", snap)
            atomic_json(run_dir / "checkpoint_latest.json", snap)
            print(f"[{utc_now()}] {variant} step={completed}/2000 L={row['L_total']:.8f} grad={row['grad_norm_pre_clip']:.5f} EMA={ema_decay:.8f} checkpoint={snap['payload_sha256']}", flush=True)
    if completed != 2000 or cursor != 8000 or ema.optimization_step != 2000:
        raise P19Blocked("STOPPED_TECHNICAL", f"{variant} endpoint count mismatch: step={completed}, cursor={cursor}, EMA={ema.optimization_step}")

    base_after = c.state_digest(base)
    experts_after = [c.state_digest(model_) for model_ in (experts or [])]
    if base_after != teacher_digest_at_start["base"] or experts_after != teacher_digest_at_start["experts"]:
        raise P19Blocked("STOPPED_TECHNICAL", f"A frozen Teacher changed during {variant} training")
    raw_digest = c.state_digest(model)
    model.cpu().eval()
    del base, experts, optimizer, lr_scheduler, beta_scheduler, train_images, index_stream
    torch.cuda.empty_cache()
    ema.to(device=torch.device("cpu"))
    final_ema_model = copy.deepcopy(model).eval()
    ema.copy_to(final_ema_model.parameters())
    ema_digest = c.state_digest(final_ema_model)
    shadow_digest = hashlib.sha256()
    for parameter, shadow in zip(final_ema_model.parameters(), ema.shadow_params):
        if not torch.equal(parameter.detach().cpu(), shadow.detach().cpu()):
            raise P19Blocked("STOPPED_TECHNICAL", "EMA copy-to model differs from EMA shadow")
    final_raw = run_dir / "final_raw"
    final_ema = run_dir / "final_ema"
    final_raw.mkdir(parents=True, exist_ok=True)
    final_ema.mkdir(parents=True, exist_ok=True)
    raw_path = final_raw / "diffusion_pytorch_model.bin"
    ema_path = final_ema / "diffusion_pytorch_model.bin"
    def save_module_atomic(module, path):
        if path.exists():
            existing = torch.load(path, map_location="cpu")
            if not isinstance(existing, torch.nn.Module) or c.state_digest(existing) != c.state_digest(module):
                raise P19Blocked("STOPPED_TECHNICAL", f"Existing final model is corrupt or different: {path}")
            return
        temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temp.open("wb") as stream:
            torch.save(module, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        c.fsync_dir(path.parent)
    save_module_atomic(model.cpu().eval(), raw_path)
    save_module_atomic(final_ema_model.cpu().eval(), ema_path)
    final_checkpoint = {"status": "COMPLETE", "optimizer_updates": completed,
                       "input_event_cursor": cursor, "raw_checkpoint": c.file_record(raw_path),
                       "raw_state_digest": raw_digest, "ema_checkpoint": c.file_record(ema_path),
                       "ema_state_digest": ema_digest, "ema_optimization_step": ema.optimization_step,
                       "ema_shadow_parameter_count": len(ema.shadow_params),
                       "ema_shadow_copy_exact": True, "source_student_sha256": c.EXPECTED_STUDENT_SHA,
                       "input_event_aggregate_sha256": c.EXPECTED_INPUT_AGGREGATE,
                       "config_hash": fingerprint["config_hash"], "model_identity_hash": fingerprint["model_identity_hash"]}
    atomic_json(run_dir / "final_checkpoint_registry.json", final_checkpoint)
    summary = {"status": "COMPLETE", "variant": variant, "optimizer_updates": completed,
               "logical_input_events": cursor, "input_event_aggregate_sha256": c.EXPECTED_INPUT_AGGREGATE,
               "training_started_from": c.EXPECTED_STUDENT_SHA, "initial_state_digest": start_digest,
               "training_data_identity": data_identity,
               "config_hash": fingerprint["config_hash"], "model_identity_hash": fingerprint["model_identity_hash"],
               "teacher_digests_before_after": {"before": teacher_digest_at_start,
                                                "after": {"base": base_after, "experts": experts_after}},
               "final_checkpoint": final_checkpoint,
               "update_log": c.file_record(log_path), "input_events": c.file_record(event_log_path),
               "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
               "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
               "elapsed_seconds": time.perf_counter() - start_perf, "resume": replay_record}
    atomic_json(run_dir / "training_summary.json", summary)
    stage_record(f"training/{variant}", "COMPLETE", optimizer_updates=completed,
                 input_event_cursor=cursor, ema_checkpoint_sha256=final_checkpoint["ema_checkpoint"]["sha256"])
    root_status("RUNNING", f"training_{variant}_complete", completed_updates=completed, variant=variant)
    print(json.dumps({"variant": variant, "status": "COMPLETE", "optimizer_updates": completed,
                      "ema_checkpoint": final_checkpoint["ema_checkpoint"]}, ensure_ascii=False, indent=2), flush=True)


def import_p11_evaluator():
    path = c.P11 / "scripts/run_p11_sampling.py"
    spec = importlib.util.spec_from_file_location("p19_p11_fixed_sampler", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load historical P11 sampler: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_p19_fid_cache(run_dir: Path) -> dict:
    source = c.P10_RUN / "torch_cache/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth"
    if not source.is_file():
        raise P19Blocked("BLOCKED_EVALUATION", f"P10 historical pytorch-fid Inception weights are missing: {source}")
    target = run_dir / "fid_helper/torch_cache/hub/checkpoints" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    source_record = c.file_record(source)
    if target.exists():
        if c.sha256_file(target) != source_record["sha256"]:
            raise P19Blocked("BLOCKED_EVALUATION", "Existing P19 FID Inception cache SHA differs from historical cache")
    else:
        shutil.copyfile(source, target)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
    os.environ["DEME_RUN_ROOT"] = str((run_dir / "fid_helper").resolve())
    os.environ["TORCH_HOME"] = str((run_dir / "fid_helper/torch_cache").resolve())
    return {"historical_source": source_record, "P19_cache_copy": c.file_record(target),
            "write_scope": "P19 output only"}


def eval_variant(variant: str, resume_auto: bool) -> None:
    if variant not in ("A", "B") or not resume_auto:
        raise P19Blocked("BLOCKED_PROTOCOL", "Evaluation requires A/B and --resume-auto")
    run_dir = c.OUT / f"runs/evaluation/{variant}_EMA"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = c.OUT / f"runs/training/{variant}/training_summary.json"
    summary = c.read_json(summary_path)
    final_record = summary["final_checkpoint"]
    ema_path = Path(final_record["ema_checkpoint"]["path"])
    if summary.get("status") != "COMPLETE" or summary.get("optimizer_updates") != 2000:
        raise P19Blocked("BLOCKED_EVALUATION", f"{variant} does not have exactly 2,000 completed updates")
    if c.sha256_file(ema_path) != final_record["ema_checkpoint"]["sha256"]:
        raise P19Blocked("BLOCKED_EVALUATION", f"{variant} final EMA checkpoint SHA mismatch")
    prereg_eval = load_prereg()["evaluation"]
    if c.sha256_file(c.REFERENCE) != prereg_eval["FID_reference_sha256"]:
        raise P19Blocked("BLOCKED_EVALUATION", "P50 FID reference SHA differs from the preregistration")
    completed_result = run_dir / "fid_result.json"
    if completed_result.is_file():
        result = c.read_json(completed_result)
        if result.get("status") != "completed" or result.get("p19_variant") != variant:
            raise P19Blocked("STOPPED_TECHNICAL", f"Existing {variant} FID result is invalid")
        return
    eval_started = run_dir / "evaluation_identity.json"
    if not eval_started.exists():
        atomic_json(eval_started, {
            "status": "RUNNING", "variant": variant, "started_utc": utc_now(),
            "final_ema_checkpoint": c.file_record(ema_path),
            "training_summary_sha256": c.sha256_file(summary_path),
            "protocol": "P50 leading DDIM, 50 steps, eta=0, seed=20261024+batch, count=50000, batch=16",
        })
    else:
        identity = c.read_json(eval_started)
        if identity.get("final_ema_checkpoint", {}).get("sha256") != c.sha256_file(ema_path):
            raise P19Blocked("STOPPED_TECHNICAL", f"Evaluation resume model identity differs for {variant}")
        if os.environ.get("P19_APPROVED_RESUME") != "YES":
            raise P19Blocked("STOPPED_TECHNICAL", f"{variant} evaluation continuation requires P19_APPROVED_RESUME=YES")
    fid_cache = prepare_p19_fid_cache(run_dir)
    atomic_json(run_dir / "fid_inception_cache.json", fid_cache)
    p11 = import_p11_evaluator()
    task_root = run_dir / "p11_compat"
    task_root.mkdir(parents=True, exist_ok=True)
    p11.P11_RUN = task_root
    p11.ev.RUN_ROOT = task_root
    p11.ev.EVAL_ROOT = task_root / "evaluations"
    p11.EMA_BASE = c.BASE_DIR
    p11.scale_model_path = lambda scale: ema_path

    def load_fixed_p50_pipe(model_kind, scale, protocol, device):
        if model_kind != "scale" or scale != "0.5" or protocol != "P50":
            raise RuntimeError("P19 evaluator only permits the registered final EMA P50 cell")
        model = torch.load(ema_path, map_location="cpu")
        if not isinstance(model, torch.nn.Module) or len(getattr(model, "adapter_list", [])) != 9:
            raise RuntimeError("Final EMA checkpoint is not a full P11 Student U-Net")
        if c.state_digest(model) != final_record["ema_state_digest"]:
            raise RuntimeError("Final EMA module state digest mismatch")
        model.eval()
        scheduler = DDIMScheduler.from_pretrained(str(c.BASE_DIR), local_files_only=True)
        pipe = DDIMPipeline(unet=model, scheduler=scheduler).to(device)
        pipe.set_progress_bar_config(disable=True)
        pipe.scheduler.set_timesteps(50, device=device)
        if pipe.scheduler.config.prediction_type != "epsilon" or len(pipe.scheduler.timesteps) != 50:
            raise RuntimeError("P19 P50 sampler configuration mismatch")
        return pipe

    p11.load_pipe = load_fixed_p50_pipe
    historical_result = c.read_json(c.P11_RESULT_PATH)
    historical_noise_path = Path(historical_result["noise_hashes"])
    historical_noise = c.read_json(historical_noise_path)["noise_sha256_by_batch"]
    if len(historical_noise) != FID_BATCHES:
        raise P19Blocked("BLOCKED_EVALUATION", "Historical P11 noise bank does not contain 3,125 batches")
    device = torch.device("cuda:0")
    c.validate_gpu(min_free_mib=3500)
    noise_probe = {}
    for batch_index in range(FID_BATCHES):
        generator = torch.Generator(device=device).manual_seed(FID_SEED + batch_index)
        noise_probe[str(batch_index)] = p11.expected_noise_hash(generator, device)
    mismatches = [key for key in sorted(historical_noise, key=int) if noise_probe.get(key) != historical_noise[key]]
    noise_preflight = {"variant": variant, "batches": len(noise_probe),
                       "exact_matches": len(noise_probe) - len(mismatches), "mismatching_batches": mismatches,
                       "all_expected_initial_noise_hashes_match_historical": not mismatches,
                       "noise_seed_rule": "20261024 + batch_index",
                       "historical_noise_file_sha256": c.sha256_file(historical_noise_path)}
    atomic_json(run_dir / "noise_bank_preflight.json", noise_preflight)
    if mismatches:
        raise P19Blocked("BLOCKED_EVALUATION", f"P50 noise bank differs from P11 at {len(mismatches)} batches")

    p11_run_result = task_root / "evaluations/scale_s0p5_P50_confirm50000_seed20261024/result.json"
    fid_marker = run_dir / "fid_computation_started.json"
    if fid_marker.exists() and not p11_run_result.is_file():
        marker = c.read_json(fid_marker)
        if marker.get("status") != "COMPLETE":
            raise P19Blocked("STOPPED_TECHNICAL", f"{variant} FID computation was interrupted; refusing a duplicate FID call")
    original_fid = p11.ev.fid_for_samples

    def guarded_fid(*args, **kwargs):
        if fid_marker.exists():
            current = c.read_json(fid_marker)
            if current.get("status") == "STARTED":
                raise P19Blocked("STOPPED_TECHNICAL", f"Refusing a second FID invocation for {variant}")
        atomic_json(fid_marker, {"status": "STARTED", "variant": variant,
                                 "started_utc": utc_now(), "sample_directory": str(args[0])})
        value = original_fid(*args, **kwargs)
        atomic_json(fid_marker, {"status": "COMPLETE", "variant": variant,
                                 "started_utc": utc_now(), "fid": float(value),
                                 "completed_utc": utc_now(), "sample_directory": str(args[0])})
        return value

    p11.ev.fid_for_samples = guarded_fid
    stage_record(f"evaluation/{variant}_EMA", "RUNNING", model_sha256=final_record["ema_checkpoint"]["sha256"])
    root_status("RUNNING", f"evaluation_{variant}", variant=variant)
    if fid_marker.exists() and c.read_json(fid_marker).get("status") == "COMPLETE" and not p11_run_result.is_file():
        raise P19Blocked("STOPPED_TECHNICAL", f"{variant} FID was computed but P11 result record is missing; refusing to recompute")
    result = p11.run_evaluation("scale", "0.5", "P50", FID_COUNT, FID_SEED)
    if result.get("status") != "completed" or result.get("samples") != FID_COUNT or result.get("batch_size") != FID_BATCH:
        raise P19Blocked("STOPPED_TECHNICAL", f"P11 evaluator returned an incomplete {variant} P50 result")
    actual_noise_path = Path(result["noise_hashes"])
    actual_noise = c.read_json(actual_noise_path)["noise_sha256_by_batch"]
    mismatches = [key for key in sorted(historical_noise, key=int) if actual_noise.get(key) != historical_noise[key]]
    if len(actual_noise) != FID_BATCHES or mismatches:
        raise P19Blocked("STOPPED_TECHNICAL", f"{variant} generated noise pairing failed: {len(mismatches)} mismatches")
    sample_dir = Path(result["samples_dir"])
    sample_count = len(list(sample_dir.glob("sample_*.png")))
    if sample_count != FID_COUNT:
        raise P19Blocked("STOPPED_TECHNICAL", f"{variant} P50 produced {sample_count} samples, expected 50,000")
    pairing = {
        "variant": variant, "historical_model_sha256": c.EXPECTED_STUDENT_SHA,
        "historical_noise_file": c.file_record(historical_noise_path),
        "generated_noise_file": c.file_record(actual_noise_path), "expected_batches": FID_BATCHES,
        "actual_batches": len(actual_noise), "exact_matching_batches": len(actual_noise) - len(mismatches),
        "mismatching_batches": mismatches, "all_3125_initial_noise_hashes_exact_match": True,
    }
    p11_sampler_path = c.P11 / "scripts/run_p11_sampling.py"
    result.update({
        "p19_variant": variant, "p19_protocol_id": load_prereg()["protocol_id"],
        "p19_endpoint": "final EMA at exactly optimizer update 2000",
        "p19_training_summary_path": str(summary_path.resolve()),
        "p19_training_summary_sha256": c.sha256_file(summary_path),
        "p19_checkpoint_path": str(ema_path.resolve()), "p19_checkpoint_sha256": c.sha256_file(ema_path),
        "p19_ema_state_digest": final_record["ema_state_digest"],
        "p19_sampler_source_path": str(p11_sampler_path.resolve()),
        "p19_sampler_source_sha256": c.sha256_file(p11_sampler_path),
        "p19_sampling_wrapper_source_path": str((c.P17 / "scripts/run_p17_fid50k.py").resolve()),
        "p19_sampling_wrapper_source_sha256": c.sha256_file(c.P17 / "scripts/run_p17_fid50k.py"),
        "p19_scheduler_config_sha256": c.sha256_file(c.BASE_DIR / "scheduler_config.json"),
        "p19_fid_reference_sha256": c.sha256_file(c.REFERENCE),
        "p19_fid_inception_weights_sha256": fid_cache["P19_cache_copy"]["sha256"],
        "p19_noise_pairing": pairing,
        "status": "completed", "sample_count_verified": sample_count,
    })
    result_path = Path(result["samples_dir"]).parent / "result.json"
    atomic_json(result_path, result)
    atomic_json(run_dir / "noise_bank_pairing.json", pairing)
    atomic_json(run_dir / "fid_result.json", result)
    atomic_json(run_dir / "samples_manifest.json", {
        "status": "COMPLETE", "sample_count": sample_count, "samples_dir": str(sample_dir.resolve()),
        "filename_pattern": "sample_{index:05d}.png", "noise_batch_count": FID_BATCHES,
        "sample_hashes_will_be_registered_during_finalization": True,
    })
    stage_record(f"evaluation/{variant}_EMA", "COMPLETE", fid=float(result["fid"]),
                 samples=sample_count, noise_batches=len(actual_noise), checkpoint_sha256=c.sha256_file(ema_path))
    root_status("RUNNING", f"evaluation_{variant}_complete", variant=variant, fid=float(result["fid"]))
    print(json.dumps({"variant": variant, "status": "COMPLETE", "fid": result["fid"],
                      "samples": sample_count, "noise_pairing": "3125/3125",
                      "checkpoint_sha256": c.sha256_file(ema_path)}, ensure_ascii=False, indent=2), flush=True)


def write_sample_hash_manifest(variant: str) -> dict:
    run_dir = c.OUT / f"runs/evaluation/{variant}_EMA"
    result = c.read_json(run_dir / "fid_result.json")
    sample_dir = Path(result["samples_dir"])
    output = run_dir / "sample_files_sha256.jsonl"
    temp = output.with_suffix(".jsonl.tmp")
    rows = 0
    with temp.open("w", encoding="utf-8") as stream:
        for index in range(FID_COUNT):
            path = sample_dir / f"sample_{index:05d}.png"
            if not path.is_file():
                raise P19Blocked("STOPPED_TECHNICAL", f"Missing generated sample: {path}")
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (32, 32):
                    raise P19Blocked("STOPPED_TECHNICAL", f"Unexpected P50 sample format: {path}")
            row = {"index": index, "path": str(path.resolve()), "size_bytes": path.stat().st_size,
                   "sha256": c.sha256_file(path)}
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            rows += 1
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, output)
    c.fsync_dir(output.parent)
    if rows != FID_COUNT:
        raise P19Blocked("STOPPED_TECHNICAL", f"Sample manifest rows={rows}, expected={FID_COUNT}")
    record = c.file_record(output)
    atomic_json(run_dir / "samples_manifest.json", {
        "status": "COMPLETE", "sample_count": rows, "sample_directory": str(sample_dir.resolve()),
        "sample_directory_size_bytes": sum(path.stat().st_size for path in sample_dir.glob("sample_*.png")),
        "sample_directory_file_count": len(list(sample_dir.glob("sample_*.png"))),
        "per_sample_manifest": record, "sample_format": "RGB 32x32 PNG",
        "checkpoint_sha256": result["p19_checkpoint_sha256"],
    })
    return {"variant": variant, "sample_count": rows, "manifest": record}


def verify_training_arm(variant: str, expected_events: list[str]) -> dict:
    run_dir = c.OUT / f"runs/training/{variant}"
    summary = c.read_json(run_dir / "training_summary.json")
    update_rows = [json.loads(line) for line in (run_dir / "update_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    event_rows = [json.loads(line) for line in (run_dir / "input_events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if summary.get("status") != "COMPLETE" or summary.get("optimizer_updates") != 2000:
        raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} summary does not report exactly 2,000 optimizer updates")
    if len(update_rows) != 2000 or [row.get("step") for row in update_rows] != list(range(1, 2001)):
        raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} update log is incomplete or has duplicated steps")
    actual_hashes = [row.get("event_sha256") for row in event_rows]
    if len(event_rows) != 8000 or actual_hashes != expected_events:
        raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} event stream is not the exact 8,000-event preregistered stream")
    aggregate = hashlib.sha256(b"".join(bytes.fromhex(value) for value in actual_hashes)).hexdigest()
    if aggregate != c.EXPECTED_INPUT_AGGREGATE or summary.get("input_event_aggregate_sha256") != aggregate:
        raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} aggregate event SHA mismatch")
    steps = [row["step"] for row in update_rows if row["step"] % 500 == 0]
    checkpoint_registry = [json.loads(line) for line in (run_dir / "checkpoint_registry.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    checkpoint_steps = [row["completed_step"] for row in checkpoint_registry]
    if checkpoint_steps[-1:] != [2000] or any(step not in checkpoint_steps for step in steps):
        raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} 500-step checkpoint registry is incomplete: {checkpoint_steps}")
    final = summary["final_checkpoint"]
    ema = final["ema_checkpoint"]
    raw = final["raw_checkpoint"]
    if c.sha256_file(Path(ema["path"])) != ema["sha256"] or c.sha256_file(Path(raw["path"])) != raw["sha256"]:
        raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} final endpoint checkpoint SHA mismatch")
    identities = [json.loads(line) for line in (run_dir / "run_identity.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not identities or any(row.get("training_data_identity") != summary.get("training_data_identity") for row in identities):
        raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} training input identity differs across run/resume records")
    return {"variant": variant, "updates": len(update_rows), "events": len(event_rows),
            "event_aggregate_sha256": aggregate, "checkpoint_steps": checkpoint_steps,
            "initial_state_digest": summary["initial_state_digest"],
            "training_data_identity": summary["training_data_identity"],
            "raw_checkpoint": raw, "ema_checkpoint": ema,
            "update_log": c.file_record(run_dir / "update_log.jsonl"),
            "event_log": c.file_record(run_dir / "input_events.jsonl"),
            "summary": c.file_record(run_dir / "training_summary.json"),
            "gradient_norm_min": min(float(row["grad_norm_pre_clip"]) for row in update_rows),
            "gradient_norm_max": max(float(row["grad_norm_pre_clip"]) for row in update_rows),
            "gradient_clip_steps": sum(bool(row["clipped"]) for row in update_rows),
            "loss_start": update_rows[0]["L_total"], "loss_end": update_rows[-1]["L_total"],
            "ema_decay_first": update_rows[0]["EMA_decay_used"],
            "ema_decay_last": update_rows[-1]["EMA_decay_used"]}


def create_reports(arms: dict, evaluations: dict, sample_manifests: dict, source_registry: dict) -> dict:
    a_fid = float(evaluations["A"]["fid"])
    b_fid = float(evaluations["B"]["fid"])
    base = P11_FID_BASELINE
    b_minus_a = b_fid - a_fid
    a_minus_base = a_fid - base
    b_minus_base = b_fid - base
    dual = b_fid < a_fid and b_fid < base
    outcome = "DUAL_IMPROVEMENT_OBSERVED" if dual else "DUAL_IMPROVEMENT_NOT_OBSERVED"
    results = {
        "protocol_id": load_prereg()["protocol_id"], "status": "COMPLETE",
        "baseline_P11_FID": base, "A_EMA_FID50K": a_fid, "B_EMA_FID50K": b_fid,
        "B_minus_A": b_minus_a, "A_minus_P11": a_minus_base, "B_minus_P11": b_minus_base,
        "dual_improvement_observed": dual, "acceptance_outcome": outcome,
        "A_optimizer_updates": arms["A"]["updates"], "B_optimizer_updates": arms["B"]["updates"],
        "A_input_events": arms["A"]["events"], "B_input_events": arms["B"]["events"],
        "P50_noise_batches_matched_each": [evaluations[k]["p19_noise_pairing"]["exact_matching_batches"] for k in ("A", "B")],
        "single_seed_only": True, "statistical_significance_claim": False,
        "p16_gate_history": "FAIL preserved", "p17_outcomes_preserved": {"A_raw_FID": 8.250585481489, "B_raw_FID": 8.099118476988},
        "p18_causal_root_cause": "UNRESOLVED", "P20_started": False,
    }
    c.write_json(c.OUT / "data/results.json", results)
    with (c.OUT / "data/results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results.keys()))
        writer.writeheader()
        writer.writerow(results)
    c.write_json(c.OUT / "data/training_arms.json", arms)
    c.write_json(c.OUT / "data/fid_results.json", evaluations)
    c.write_json(c.OUT / "data/sample_manifests.json", sample_manifests)

    reports = c.OUT / "验收"
    report_text = {
        "00_MASTER_INDEX_AND_STATUS.md": f"""# DeMe-P19 验收总览

状态：**COMPLETE**。固定协议的预检、A/B 训练、两次最终 EMA P50-FID-50K、证据核验与精简 ZIP 均完成。P20 未启动。

## 科研结论

判定：**{outcome}**。P11 原始 s=0.5 FID={base:.15f}；A 最终 EMA FID={a_fid:.15f}；B 最终 EMA FID={b_fid:.15f}。B−A={b_minus_a:+.15f}，A−P11={a_minus_base:+.15f}，B−P11={b_minus_base:+.15f}。双重改善判据严格为 B<A 且 B<P11。本结果来自单一训练 seed，不构成统计显著性结论。

## 交付导航

- [资产与协议审计](01_ASSET_AND_PROTOCOL_AUDIT.md)
- [实现、损失与梯度测试](02_IMPLEMENTATION_AND_GRADIENT_TESTS.md)
- [tmux 与恢复审计](03_TMUX_AND_RECOVERY_AUDIT.md)
- [A/B 训练结果](04_PAIRED_TRAINING_A_B.md)
- [FID-50K 结果](05_FID50K_RESULTS.md)
- [科研结论与局限](06_SCIENTIFIC_CONCLUSION_AND_LIMITATIONS.md)
- 机器数据：`data/results.json`、`data/results.csv`、`data/evidence_registry.json`
- 精简包：`deliverables/DEME_P19_STABLE_POSTMERGE_KD_AB_20261119.zip`，外置 SHA256 sidecar。

## 实际执行

- 训练：A={arms['A']['updates']}、B={arms['B']['updates']} optimizer updates；每组 8,000 个配对逻辑输入事件。
- 正式新 FID：A/B 各 1 次，50,000 张、3,125 批；无中途评价或额外 seed。
- 终点：各组 step-2000 EMA；raw checkpoint 仅审计。
- P10–P18 资产仅读；P16 Gate FAIL、P17 退化、P18 根因未决均未改写。
- 完成后停止，没有启动 P20。
""",
        "01_ASSET_AND_PROTOCOL_AUDIT.md": f"""# 资产身份与协议审计

## 模型身份

- P11 s=0.5 Student：SHA256 `{c.EXPECTED_STUDENT_SHA}`；337 state tensors、9 Projection；完整 state digest `{arms['A']['initial_state_digest']}`。A/B 各自从同一文件初始化。
- P10 EMA base Teacher：SHA256 `{c.EXPECTED_BASE_SHA}`；来自实际 P10 `DDPMPipeline.from_pretrained(model_config_name_or_path).unet`，冻结并 `eval()`。
- P10 四支 EMA 专家：B0 `{c.EXPECTED_EXPERT_SHA[0]}`，B1 `{c.EXPECTED_EXPERT_SHA[1]}`，B2 `{c.EXPECTED_EXPERT_SHA[2]}`，B3 `{c.EXPECTED_EXPERT_SHA[3]}`；按 P10 基座加九个 Projection 后 strict-load。

完整 tensor schema、实际文件路径/大小/SHA、Teacher 状态、P10 EMA 解析参数见 `runs/preflight/asset_identity.json`、`protocol/resolved_ema_config.json` 和 `code/source_manifest.json`。

## P10 EMA 真实配置

实际 P10 trainer 显式传入 `decay=0.9999`、`use_ema_warmup=True`、`inv_gamma=1.0`、`power=0.75`、`model_cls=UNet2DModel`、`model_config=model.config`；真实已执行命令启用 `--use_ema` 且没有 EMA override，CLI 默认值已核实。`min_decay=0.0` 与 `update_after_step=0` 来自 P10 实际导入 Diffusers 源码默认值。P10 在每个成功 optimizer update 后执行 `ema_model.step(model.parameters())`。完整源 SHA 和衰减语义已封存。

## 训练差异

P10 是时间区间专家训练，有 base Teacher consistency 与 EMA；P17 全时步 Student 从合并模型训练，未启用 EMA、未启用裁剪、LR `2e-5`，端点为 raw Student。P19 两组共同使用 P10 base consistency、P10 EMA、global-norm clip=1.0、LR `2e-6`；两组复用 P17 全局冻结输入流，2000 updates。A/B 仅差固定 `0.25 × routed expert KD`。P19 是匹配稳定条件下的 KD 增益检验，不识别 P17 单项退化原因。

逐字段数据见 `runs/preflight/protocol_diff.json`；此处数值依据已执行历史 config/command/trainer 审计。
""",
        "02_IMPLEMENTATION_AND_GRADIENT_TESTS.md": f"""# 实现、损失与梯度测试

损失采用每样本 CHW 均值再 batch 均值：`L_noise=MSE(eps_student, eps)`；`L_base=MSE(eps_student, eps_base)`；`L_exp=MSE(eps_student, eps_routed)`。A=`L_noise+L_base`；B=`L_noise+L_base+0.25 L_exp`。所有 Teacher 冻结、eval、no-grad。

路由边界核对 `[0,249]→B0`、`[250,499]→B1`、`[500,749]→B2`、`[750,999]→B3`。在同一固定输入上，A 与 B(λ=0) 的 loss 差 `{c.read_json(c.OUT / 'runs/preflight/loss_and_gradient_audit.json')['loss_abs_difference']:.9g}`、全部可训练参数最大梯度差 `{c.read_json(c.OUT / 'runs/preflight/loss_and_gradient_audit.json')['maximum_absolute_gradient_difference']:.9g}`，容差均为 `1e-6`。正常 λ=0.25 的 KD 梯度有限且非零；Teacher 无梯度且前后 state digest 未变。

P10 EMA step-0 shadow 与 Student 相同；A/B 每次成功 optimizer 更新后各执行一次相同 EMA。两组 final EMA copy-to 完整状态一致。EMA 与资源 smoke 的详细记录见 `runs/preflight/smoke.json`、各 `training_summary.json`。
""",
        "03_TMUX_AND_RECOVERY_AUDIT.md": f"""# tmux 与恢复审计

tmux session 固定为 `deme_p19_stable_kd`。启动器 SHA `{c.sha256_file(c.OUT / 'scripts/launch_tmux.sh')}`；流水线 SHA `{c.sha256_file(c.OUT / 'scripts/pipeline_tmux.sh')}`。正式阶段由独立 shell 流水线依次执行 preflight→A→B→A EMA P50→B EMA P50→finalize。命令输出与 heartbeat 保存在 `logs/`。

每 500 个 optimizer updates 原子提交包含 raw Student、EMA、AdamW、LR scheduler、Python/NumPy/CPU/CUDA RNG、step/cursor 与身份/config hash 的快照，并只保留最近两份完整快照；各快照 SHA/step 见 `runs/training/A/checkpoint_registry.jsonl` 与 `runs/training/B/checkpoint_registry.jsonl`。本次训练未要求中断恢复时，恢复记录为空；若发生恢复则 `resume_audit.jsonl` 保存核验记录。训练日志每次更新落盘，状态每 50 updates 更新。

阶段状态与管线日志可交叉核验。输入日志以 checkpoint cursor 截断后续未提交行；不会从新随机流或不同初始化接续。P20 未进入流水线。
""",
        "04_PAIRED_TRAINING_A_B.md": f"""# 配对训练结果

| 组 | updates | 逻辑输入事件 | 最终 raw SHA | 最终 EMA SHA | FID |
|---|---:|---:|---|---|---:|
| A | {arms['A']['updates']} | {arms['A']['events']} | `{arms['A']['raw_checkpoint']['sha256']}` | `{arms['A']['ema_checkpoint']['sha256']}` | {a_fid:.15f} |
| B | {arms['B']['updates']} | {arms['B']['events']} | `{arms['B']['raw_checkpoint']['sha256']}` | `{arms['B']['ema_checkpoint']['sha256']}` | {b_fid:.15f} |

A/B 初始 state digest 相同：`{arms['A']['initial_state_digest']}`。两组各自的 8,000 个逐事件 SHA 完全等于冻结的 P17 输入流，聚合 SHA=`{c.EXPECTED_INPUT_AGGREGATE}`。A/B 的训练配置、seed、数据、timestep、epsilon、optimizer、LR、裁剪、EMA 一致，B 只有额外固定 λ=0.25 的四专家路由输出 KD。完整逐步 loss/梯度/clip/EMA 日志位于 `runs/training/A|B/update_log.jsonl`。

每组恰好 2,000 条已提交 optimizer update；训练总结与快照登记有完整检查记录。不得用中间状态或 raw 模型替代最终 EMA。
""",
        "05_FID50K_RESULTS.md": f"""# P50 FID-50K 结果

| 模型 | FID-50K | 与 P11 差值 |
|---|---:|---:|
| P11 原始 DeMe s=0.5（既有） | {base:.15f} | — |
| P19 A 最终 EMA | {a_fid:.15f} | {a_minus_base:+.15f} |
| P19 B 最终 EMA | {b_fid:.15f} | {b_minus_base:+.15f} |

`B−A={b_minus_a:+.15f}`。严格双重改善判据：`FID_B < FID_A` 且 `FID_B < 5.408982766483007`，结果 **{outcome}**。A/B 均只对 step-2000 EMA 调用一次 P50 FID-50K；每组 50,000 张、3,125 批×16，噪声 bank 均与 P11 逐批匹配 3,125/3,125。采样为 leading 50-step DDIM、eta=0，seed=`20261024+batch_index`，root EMA scheduler、历史 reference SHA 和 pytorch-fid 0.3.0。

原始评估 JSON、noise hashes、配对表和样本逐图 SHA manifest 位于 `runs/evaluation/A_EMA`、`runs/evaluation/B_EMA`；没有额外重测 P11、raw 或其他 seed。
""",
        "06_SCIENTIFIC_CONCLUSION_AND_LIMITATIONS.md": f"""# 科研结论与局限

本轮检验的是：在同一合并 Student、同一固定训练流和相同稳定训练条件下，额外加入四专家 timestep 路由 KD 是否同时胜过无 KD 配对对照与历史原始 Student。实测 B−A=`{b_minus_a:+.15f}`，B−P11=`{b_minus_base:+.15f}`，判定 **{outcome}**。

只当 B 的最终 EMA FID 同时低于 A 与 P11 的 `5.408982766483007` 才观察到双重改善。FID 更低表示在本固定协议下数值更好；若任一条件不满足，本实验未显示目标中的双重性能收益。单一 seed、每组单次 FID，不能据此声称统计显著或稳定优越，也不能声称知识蒸馏首次用于 DeMe。

P19 的 A/B 只隔离额外 expert-KD 项。A/B 共用的 base Teacher consistency、EMA、clip 与低 LR 不能单独归因于任何一个对 P17 的修复作用；P17 根因仍未由本轮识别。本轮没有搜索系数、学习率、步数或专家，没有按中间指标选 checkpoint；P16 Gate FAIL、P17 退化、P18 根因未决均保持历史状态。实验现已停止，不启动 P20。
""",
    }
    for name, content in report_text.items():
        atomic_text(reports / name, content)
    c.write_json(c.OUT / "data/acceptance.json", {
        "status": "COMPLETE", "outcome": outcome, "preflight": c.read_json(c.OUT / "runs/preflight/preflight_status.json"),
        "training_arms": arms, "evaluation_fids": {k: evaluations[k]["fid"] for k in ("A", "B")},
        "sample_manifests": sample_manifests, "source_registry": source_registry,
        "P10_to_P18_modified": False, "P20_started": False,
    })
    return results


def build_evidence_registry() -> dict:
    registry = {"generated_utc": utc_now(), "output_root": str(c.OUT.resolve()),
                "files": [], "excluded_large_artifacts": []}
    excluded_names = {"evidence_registry.json"}
    for path in sorted(c.OUT.rglob("*")):
        if not path.is_file() or path.name in excluded_names:
            continue
        relative = path.relative_to(c.OUT)
        if "samples" in relative.parts and path.suffix.lower() == ".png":
            continue
        if path.name.endswith(".bin") or path.suffix.lower() in (".pt", ".pth", ".ckpt"):
            registry["excluded_large_artifacts"].append(c.file_record(path))
            continue
        if relative.parts and relative.parts[0] == "deliverables":
            continue
        registry["files"].append({"relative_path": str(relative), **c.file_record(path)})
    c.write_json(c.OUT / "data/evidence_registry.json", registry)
    return registry


def create_zip_and_verify() -> dict:
    archive_path = c.ROOT / "deliverables/DEME_P19_STABLE_POSTMERGE_KD_AB_20261119.zip"
    sidecar = Path(str(archive_path) + ".sha256")
    temp_archive = archive_path.with_suffix(".zip.tmp")
    excluded_parts = {"samples", "snapshots"}
    with zipfile.ZipFile(temp_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(c.OUT.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(c.OUT)
            if any(part in excluded_parts for part in relative.parts):
                continue
            if path.suffix.lower() in (".bin", ".pt", ".pth", ".ckpt"):
                continue
            if path.name.endswith(".zip") and path.parent != (c.OUT / "protocol"):
                continue
            archive.write(path, arcname=str(Path(c.OUT.name) / relative))
    with temp_archive.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temp_archive, archive_path)
    c.fsync_dir(archive_path.parent)
    archive_sha = c.sha256_file(archive_path)
    atomic_text(sidecar, f"{archive_sha}  {archive_path.name}\n")
    with zipfile.ZipFile(archive_path, "r") as archive:
        bad = archive.testzip()
        names = archive.namelist()
        required = ["验收/00_MASTER_INDEX_AND_STATUS.md", "验收/06_SCIENTIFIC_CONCLUSION_AND_LIMITATIONS.md",
                    "data/results.json", "data/results.csv", "data/evidence_registry.json",
                    "runs/evaluation/A_EMA/fid_result.json", "runs/evaluation/B_EMA/fid_result.json"]
        missing = [name for name in required if f"{c.OUT.name}/{name}" not in names]
        prohibited = [name for name in names if name.lower().endswith(".png") or "/samples/" in name or name.lower().endswith((".bin", ".pt", ".pth", ".ckpt"))]
        if bad or missing or prohibited:
            raise P19Blocked("BLOCKED_DELIVERY", f"ZIP verification failed: bad={bad}, missing={missing}, prohibited={prohibited[:5]}")
    return {"archive_path": str(archive_path.resolve()), "archive_sha256": archive_sha,
            "sidecar_path": str(sidecar.resolve()), "sidecar_sha256": c.sha256_file(sidecar),
            "archive_members": len(names), "zip_test": "PASS", "required_members_present": required,
            "prohibited_model_or_sample_files": 0}


def finalize() -> None:
    stage_record("finalize", "RUNNING")
    root_status("RUNNING", "finalize")
    preflight_status = c.read_json(c.OUT / "runs/preflight/preflight_status.json")
    if preflight_status.get("status") != "PASS":
        raise P19Blocked("BLOCKED_FINAL_AUDIT", "Cannot finalize without passing preflight")
    expected_events = c.read_json(c.EVENT_HASH_PATH)["event_sha256_by_microbatch"]
    arms = {variant: verify_training_arm(variant, expected_events) for variant in ("A", "B")}
    if arms["A"]["initial_state_digest"] != arms["B"]["initial_state_digest"]:
        raise P19Blocked("BLOCKED_FINAL_AUDIT", "A/B initial Student state digests are not identical")
    if arms["A"]["training_data_identity"] != arms["B"]["training_data_identity"]:
        raise P19Blocked("BLOCKED_FINAL_AUDIT", "A/B decoded training image identities differ")
    evaluations = {variant: c.read_json(c.OUT / f"runs/evaluation/{variant}_EMA/fid_result.json") for variant in ("A", "B")}
    for variant, result in evaluations.items():
        if result.get("status") != "completed" or result.get("samples") != FID_COUNT or result.get("noise_hash_count") != FID_BATCHES:
            raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} final P50 result incomplete")
        if result.get("p19_noise_pairing", {}).get("exact_matching_batches") != FID_BATCHES:
            raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} did not match all historical noise batches")
        prereg_eval = load_prereg()["evaluation"]
        if result.get("p19_fid_reference_sha256") != prereg_eval["FID_reference_sha256"]:
            raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} FID reference SHA is not the preregistered reference")
        if result.get("fid_implementation") != "pytorch-fid==0.3.0; InceptionV3 pool3/2048D":
            raise P19Blocked("BLOCKED_FINAL_AUDIT", f"{variant} FID implementation is not the preregistered library")
    sample_manifests = {variant: write_sample_hash_manifest(variant) for variant in ("A", "B")}
    source_manifest = c.read_json(c.OUT / "code/source_manifest.json")
    source_mismatches = []
    for label, record in source_manifest["sources"].items():
        live_path = Path(record["path"])
        if not live_path.is_file() or c.sha256_file(live_path) != record["sha256"]:
            source_mismatches.append(label)
    if source_mismatches:
        raise P19Blocked("BLOCKED_SOURCE_PROVENANCE", f"Historical source hashes changed after preflight: {source_mismatches}")
    # Refresh code snapshot from the exact executed files after all commands are complete.
    code_snapshot = c.OUT / "code/executed"
    code_snapshot.mkdir(parents=True, exist_ok=True)
    for name in ("run_p19.py", "p19_common.py", "launch_tmux.sh", "pipeline_tmux.sh"):
        shutil.copyfile(c.OUT / "scripts" / name, code_snapshot / name)
    p17_source = (c.P17 / "scripts/train_p17.py").read_text(encoding="utf-8").splitlines(keepends=True)
    p19_source = (c.OUT / "scripts/run_p19.py").read_text(encoding="utf-8").splitlines(keepends=True)
    diff_text = "".join(__import__("difflib").unified_diff(
        p17_source, p19_source, fromfile="P17/scripts/train_p17.py", tofile="P19/scripts/run_p19.py"))
    atomic_text(c.OUT / "code/P17_to_P19_training_diff.txt", diff_text)
    code_hashes = {path.name: c.file_record(path) for path in sorted(code_snapshot.iterdir()) if path.is_file()}
    atomic_json(c.OUT / "code/executed/source_sha256.json", code_hashes)

    results = create_reports(arms, evaluations, sample_manifests, source_manifest["sources"])
    checklist = (c.OUT / "protocol/P19_验收清单.md").read_text(encoding="utf-8")
    completed_checklist = "# P19 验收清单（完成记录）\n\n执行状态：COMPLETE。逐项 evidence 路径与机器记录见主索引和 `data/acceptance.json`。\n\n" + checklist.replace("- [ ]", "- [x]")
    atomic_text(c.OUT / "验收/P19_验收清单_COMPLETED.md", completed_checklist)
    registry = build_evidence_registry()
    c.write_json(c.OUT / "data/evidence_registry.json", registry)
    bundle = create_zip_and_verify()
    atomic_json(c.OUT / "data/bundle_verification.json", bundle)
    # The bundle verification is intentionally externalized to avoid a self-referential archive hash.
    root_status("COMPLETE", "stopped_after_P19", outcome=results["acceptance_outcome"],
                FID_A=results["A_EMA_FID50K"], FID_B=results["B_EMA_FID50K"],
                archive_path=bundle["archive_path"], archive_sha256=bundle["archive_sha256"],
                P20_started=False)
    stage_record("finalize", "COMPLETE", archive_sha256=bundle["archive_sha256"],
                 acceptance_outcome=results["acceptance_outcome"])
    print(json.dumps({"status": "COMPLETE", "results": results, "bundle": bundle}, ensure_ascii=False, indent=2), flush=True)


def failure_status(status: str, stage: str, exc: BaseException) -> None:
    payload = {"status": status, "stage": stage, "failed_utc": utc_now(),
               "failure_type": type(exc).__name__, "failure_message": str(exc),
               "traceback": traceback.format_exc(), "P20_started": False}
    try:
        atomic_json(c.OUT / "evidence/failure.json", payload)
        root_status(status, stage, failure_type=type(exc).__name__, failure_message=str(exc), P20_started=False)
        stage_record(stage, status, failure_type=type(exc).__name__, failure_message=str(exc))
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Fixed, preregistered DeMe-P19 A/B workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--variant", choices=("A", "B"), required=True)
    train_parser.add_argument("--resume-auto", action="store_true")
    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--variant", choices=("A", "B"), required=True)
    eval_parser.add_argument("--resume-auto", action="store_true")
    subparsers.add_parser("finalize")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    stage = args.command
    try:
        if args.command == "preflight":
            stage = "preflight"
            preflight()
        elif args.command == "train":
            stage = f"training_{args.variant}"
            train(args.variant, args.resume_auto)
        elif args.command == "eval":
            stage = f"evaluation_{args.variant}"
            eval_variant(args.variant, args.resume_auto)
        elif args.command == "finalize":
            stage = "finalize"
            finalize()
        return 0
    except P19Blocked as exc:
        failure_status(exc.status, stage, exc)
        print(f"{exc.status}: {exc}", file=sys.stderr, flush=True)
        return exc.code
    except BaseException as exc:
        failure_status("STOPPED_TECHNICAL", stage, exc)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

