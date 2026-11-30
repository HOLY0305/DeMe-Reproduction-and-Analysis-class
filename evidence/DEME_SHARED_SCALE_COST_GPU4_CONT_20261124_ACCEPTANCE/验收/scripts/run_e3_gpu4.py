#!/usr/bin/env python3
"""Resume the frozen DeMe E3 comparison on physical GPU4 only."""
from __future__ import annotations

import csv
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = ROOT / "deliverables/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124"
ACCEPT = TASK / "验收"
RUNS = TASK / "runs"
FROZEN = ROOT / "deliverables/DEME_SHARED_SCALE_COST_20261124/验收"
P11 = ROOT / "deliverables/DEME_EMA_DIAGNOSIS_P11_20261109"
P10 = ROOT / "deliverables/DEME_BASE_SENSITIVITY_20261108"
P20 = ROOT / "deliverables/DEME_P20_FINAL_ACCEPTANCE_20261121"
P20_RUN = ROOT / "deliverables/DEME_EMA_MERGE_SCALE_P20_20261119"
P10_RUN = P10 / "runs/ema_full_finetune_baseline"
EMA_BASE = P10 / "assets/ema_converted_base"
GPU_INDEX = 4
GPU_UUID = "GPU-3a7025c4-24ad-b208-05dc-1ce06408a8aa"
EXPECTED_BASE = "7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9"
EXPECTED_EXPERTS = [
    "80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5",
    "ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d",
    "5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e",
    "2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5",
]
EXPLORATION_COUNT = 4_992
EXPLORATION_BATCH = 16
EXPLORATION_SEED = 20261109
CONFIRMATION_COUNT = 50_000
CONFIRMATION_BATCH = 16
CONFIRMATION_SEED = 20261024
FID_REFERENCE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz"
P11_SAMPLER_SOURCE = P11 / "scripts/run_p11_sampling.py"
P5_HELPER_SOURCE = ROOT / "deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py"
GPU4_HELPER = ACCEPT / "scripts/pinned_evaluate_and_merge_gpu4.py"
GPU4_SAMPLER = ACCEPT / "scripts/run_gpu4_sampling.py"
PLAN_PATH = ACCEPT / "data/frozen_execution_plan.json"
STATE_PATH = RUNS / "execution_state.json"
MODEL_REGISTRY_PATH = RUNS / "merge_models/merge_registry.json"
RESULTS_PATH = ACCEPT / "data/results.csv"
CONFIRMATIONS_PATH = ACCEPT / "data/confirmations.csv"

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["PYTHONPATH"] = str(ROOT / "deliverables/P06_20261020_01/source/patched") + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(ROOT / "deliverables/P06_20261020_01/source/patched"))

import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state_of(value):
    return value.state_dict() if isinstance(value, torch.nn.Module) else value


def state_digest(path: Path) -> str:
    obj = torch.load(path, map_location="cpu")
    state = state_of(obj)
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        v = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(v.dtype).encode())
        h.update(json.dumps(list(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def compare_states(left: Path, right: Path) -> dict:
    a = state_of(torch.load(left, map_location="cpu"))
    b = state_of(torch.load(right, map_location="cpu"))
    if set(a) != set(b):
        return {"same_keys": False, "left_keys": len(a), "right_keys": len(b), "max_abs_error": None, "bitwise_equal": False}
    max_error = 0.0
    unequal = []
    for key in a:
        x, y = a[key], b[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            return {"same_keys": True, "shape_dtype_mismatch_at": key, "max_abs_error": None, "bitwise_equal": False}
        if x.is_floating_point():
            max_error = max(max_error, float((x - y).abs().max().item()) if x.numel() else 0.0)
        if not torch.equal(x, y):
            unequal.append(key)
    return {"same_keys": True, "tensor_count": len(a), "max_abs_error": max_error, "non_bitwise_equal_tensor_count": len(unequal), "first_unequal_keys": unequal[:10], "bitwise_equal": not unequal}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}"
    print(line, flush=True)
    path = TASK / "logs/pipeline.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def physical_gpu_status() -> dict:
    row = subprocess.check_output(
        ["nvidia-smi", "-i", str(GPU_INDEX), "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    values = [x.strip() for x in row]
    return {"index": int(values[0]), "uuid": values[1], "name": values[2], "memory_used_mib": int(values[3]), "memory_free_mib": int(values[4]), "memory_total_mib": int(values[5]), "utilization_percent": int(values[6])}


def lock_pipeline():
    path = RUNS / "pipeline.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another GPU4 pipeline process holds the execution lock") from exc
    handle.write(f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    handle.flush()
    return handle


def frozen_candidates() -> tuple[list[dict], list[dict], str]:
    registry_path = FROZEN / "data/e3_candidate_registry.csv"
    digest = sha256(registry_path)
    all_rows = read_csv(registry_path)
    remaining = [r for r in all_rows if r["candidate_id"] == "scale_s0.25" or r["candidate_id"].startswith("transfer_")]
    if len(all_rows) != 17 or len(remaining) != 13:
        raise RuntimeError(f"Frozen list mismatch: all={len(all_rows)}, remaining={len(remaining)}")
    ids = [r["candidate_id"] for r in remaining]
    expected_ids = ["scale_s0.25"] + [
        f"transfer_b{d}_to_b{r}" for d in range(4) for r in range(4) if d != r
    ]
    if ids != expected_ids:
        raise RuntimeError(f"Frozen candidate order changed: {ids}")
    return all_rows, remaining, digest


def source_hashes() -> dict:
    sources = {
        "p10_ema_base": EMA_BASE / "diffusion_pytorch_model.bin",
        "p10_merge_code": ROOT / "deliverables/P06_20261020_01/source/patched/merge.py",
        "p10_task_vectors_code": ROOT / "deliverables/P06_20261020_01/source/patched/task_vectors.py",
        "p11_original_sampler": P11_SAMPLER_SOURCE,
        "p5_original_evaluation_helper": P5_HELPER_SOURCE,
        "gpu4_sampler_copy": GPU4_SAMPLER,
        "gpu4_evaluation_helper_copy": GPU4_HELPER,
        "gpu4_driver": Path(__file__).resolve(),
        "p50_scheduler_config": EMA_BASE / "scheduler_config.json",
        "fid_reference": FID_REFERENCE,
    }
    return {name: {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size} for name, path in sources.items()}


def make_or_check_plan(all_rows: list[dict], remaining: list[dict], registry_sha: str) -> dict:
    base_path = EMA_BASE / "diffusion_pytorch_model.bin"
    if sha256(base_path) != EXPECTED_BASE:
        raise RuntimeError("P10 VainF EMA base SHA256 mismatch")
    experts = []
    for i, expected in enumerate(EXPECTED_EXPERTS):
        branch = P10_RUN / f"branch_{i:02d}"
        status = branch / "status.txt"
        checkpoint = branch / "output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        if not status.is_file() or not status.read_text().startswith("COMPLETE updates=20000 "):
            raise RuntimeError(f"P10 expert branch {i} is not COMPLETE at 20K")
        observed = sha256(checkpoint)
        if observed != expected:
            raise RuntimeError(f"P10 expert branch {i} SHA mismatch: {observed}")
        experts.append({"branch": i, "checkpoint": str(checkpoint), "sha256": observed})
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "Tesla V100-SXM2-32GB":
        raise RuntimeError("CUDA_VISIBLE_DEVICES did not expose exactly physical GPU4 as logical cuda:0")
    gpu = physical_gpu_status()
    if gpu["index"] != 4 or gpu["uuid"] != GPU_UUID:
        raise RuntimeError(f"Physical GPU4 identity changed: {gpu}")
    process_report = subprocess.check_output(["nvidia-smi", "-i", str(GPU_INDEX)], text=True)
    if gpu["utilization_percent"] != 0 or gpu["memory_used_mib"] > 100 or "No running processes found" not in process_report:
        raise RuntimeError(f"GPU4 is not idle at pipeline start; refusing to use another GPU or share this device: {gpu}")
    plan = {
        "status": "FROZEN_BEFORE_NEW_MERGE_OR_EVALUATION",
        "experiment": "DeMe shared update / low-cost merge calibration continuation E3",
        "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": {"physical_index": 4, "uuid": GPU_UUID, "cuda_visible_devices_at_launch": "4", "logical_device": "cuda:0", "name": gpu["name"]},
        "base": {"path": str(base_path), "sha256": EXPECTED_BASE},
        "experts": experts,
        "protocol": {"sampler": "P50 leading DDIM", "steps": 50, "exploration_samples": EXPLORATION_COUNT, "batch_size": EXPLORATION_BATCH, "exploration_seed": EXPLORATION_SEED, "confirmation_samples": CONFIRMATION_COUNT, "confirmation_batch_size": CONFIRMATION_BATCH, "confirmation_seed": CONFIRMATION_SEED, "fid_reference_sha256": sha256(FID_REFERENCE), "fid": "pytorch-fid==0.3.0, InceptionV3 pool3/2048D"},
        "limits": {"new_exploration_candidates_max": 13, "new_50000_confirmations_max": 2, "search_space": "the previously frozen 17-point list only"},
        "frozen_registry": {"path": str(FROZEN / "data/e3_candidate_registry.csv"), "sha256": registry_sha, "all_candidates": all_rows, "remaining_candidates": remaining},
        "sources": source_hashes(),
        "preexisting_s075_identity": json.loads((ACCEPT / "data/s075_identity_audit.json").read_text()),
    }
    if PLAN_PATH.is_file():
        old = json.loads(PLAN_PATH.read_text())
        for key in ("gpu", "base", "experts", "protocol", "limits", "frozen_registry", "sources"):
            if old.get(key) != plan.get(key):
                raise RuntimeError(f"Frozen plan changed at {key}; refusing to resume")
        return old
    write_json(PLAN_PATH, plan)
    return plan


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_expert_paths() -> list[Path]:
    paths = []
    for i, expected in enumerate(EXPECTED_EXPERTS):
        path = P10_RUN / f"branch_{i:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        if sha256(path) != expected:
            raise RuntimeError(f"Expert {i} changed after plan freeze")
        paths.append(path)
    return paths


def get_state() -> dict:
    if not STATE_PATH.is_file():
        value = {"status": "RUNNING", "stage": "PLAN_FROZEN", "plan_sha256": sha256(PLAN_PATH), "completed_merges": [], "completed_explorations": [], "completed_confirmations": [], "started_local": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        write_json(STATE_PATH, value)
        return value
    value = json.loads(STATE_PATH.read_text())
    if value.get("plan_sha256") != sha256(PLAN_PATH):
        raise RuntimeError("Execution state plan hash differs; refusing to resume")
    return value


def update_state(state: dict, **updates) -> None:
    state.update(updates)
    state["updated_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(STATE_PATH, state)


def merge_all(remaining: list[dict], state: dict) -> tuple[dict, object]:
    ev = import_module("gpu4_merge_helper", GPU4_HELPER)
    ev.RUN_ROOT = RUNS
    ev.EVAL_ROOT = RUNS / "evaluations"
    ev.MODEL_DIR = EMA_BASE
    ev.GPU_UUID = GPU_UUID
    experts = get_expert_paths()
    registry = {"task": "P10 official DeMe TaskVector merge for the frozen GPU4 continuation", "base_sha256": sha256(EMA_BASE / "diffusion_pytorch_model.bin"), "expert_sha256s": [sha256(x) for x in experts], "p06_merge_sha256": sha256(ROOT / "deliverables/P06_20261020_01/source/patched/merge.py"), "p06_task_vectors_sha256": sha256(ROOT / "deliverables/P06_20261020_01/source/patched/task_vectors.py"), "plan_sha256": sha256(PLAN_PATH), "gpu_uuid_for_evaluation": GPU_UUID, "ema": {}}
    if MODEL_REGISTRY_PATH.is_file():
        prior = json.loads(MODEL_REGISTRY_PATH.read_text())
        if prior.get("plan_sha256") != registry["plan_sha256"] or prior.get("expert_sha256s") != registry["expert_sha256s"]:
            raise RuntimeError("Existing merge registry belongs to a different frozen configuration")
        registry["ema"].update(prior.get("ema", {}))
    for row in remaining:
        cid = row["candidate_id"]
        weights = tuple(json.loads(row["weights"]))
        merged_dir = RUNS / "merge_models" / cid
        merged_path = merged_dir / "diffusion_pytorch_model.bin"
        if cid in registry["ema"]:
            item = registry["ema"][cid]
            if not merged_path.is_file() or sha256(merged_path) != item["model_sha256"]:
                raise RuntimeError(f"Previously registered candidate checkpoint is missing or changed: {cid}")
        else:
            if merged_path.exists():
                raise RuntimeError(f"Unregistered partial merge exists for {cid}; inspect before resuming")
            started = time.perf_counter()
            merged_path = ev.merge_candidate(weights, experts, merged_dir)
            merge_seconds = time.perf_counter() - started
            started = time.perf_counter()
            formula_error = ev.validate_final_merge(weights, experts, merged_path)
            validation_seconds = time.perf_counter() - started
            if formula_error > 1e-6:
                raise RuntimeError(f"Merge formula validation failed for {cid}: {formula_error}")
            item = {"candidate_id": cid, "weights": list(weights), "weights_sum": float(sum(weights)), "model_checkpoint": str(merged_path.resolve()), "model_sha256": sha256(merged_path), "model_state_sha256": state_digest(merged_path), "merge_formula_max_abs_error": formula_error, "merge_seconds": merge_seconds, "formula_validation_seconds": validation_seconds, "merge_method": "P06 patched merge.py / TaskVector.learn_addition", "source_base_sha256": registry["base_sha256"], "source_expert_sha256s": registry["expert_sha256s"]}
            registry["ema"][cid] = item
            write_json(MODEL_REGISTRY_PATH, registry)
            log(f"MERGED {cid} weights={list(weights)} sha256={item['model_sha256']} merge_s={merge_seconds:.2f} formula_error={formula_error:.3g}")
        if cid not in state["completed_merges"]:
            state["completed_merges"].append(cid)
            update_state(state, stage="MERGES_COMPLETE_CANDIDATES_IN_PROGRESS")
    # Write a sampling registry in the same schema used by the P11 runner.
    write_json(MODEL_REGISTRY_PATH, registry)
    identity = {}
    p20_paths = {
        0.25: P20_RUN / "runs/merges/scale_s0p25/diffusion_pytorch_model.bin",
    }
    for row in remaining:
        cid = row["candidate_id"]
        item = registry["ema"][cid]
        scale_text = row.get("scale", "")
        if scale_text:
            scale = float(scale_text)
            other = None
            if scale in p20_paths:
                other = p20_paths[scale]
            if other and other.is_file():
                identity[cid] = {"reference_path": str(other), "reference_sha256": sha256(other), "comparison": compare_states(merged_path_for(registry, cid), other)}
    write_json(ACCEPT / "data/new_grid_model_identity_audit.json", identity)
    return registry, ev


def merged_path_for(registry: dict, cid: str) -> Path:
    return Path(registry["ema"][cid]["model_checkpoint"])


def historical_explorations(all_rows: list[dict], expected_noise: dict) -> dict[str, dict]:
    map_by_id = {
        "scale_s0": "scale_s0p0",
        "scale_s0.5": "scale_s0p5",
        "scale_s0.75": "scale_s0p75",
        "scale_s1": "scale_s1p0",
    }
    ret = {}
    for cid, tag in map_by_id.items():
        task = f"{tag}_P50_explore4992_seed20261109"
        folder = P11 / "runs" / "evaluations" / task
        result = json.loads((folder / "result.json").read_text())
        noise = json.loads((folder / "noise_bank_hashes.json").read_text())["noise_sha256_by_batch"]
        if result.get("status") != "completed" or result.get("samples") != EXPLORATION_COUNT or result.get("seed") != EXPLORATION_SEED:
            raise RuntimeError(f"Historical P11 exploration is incomplete or mismatched: {cid}")
        if len(noise) != EXPLORATION_COUNT // EXPLORATION_BATCH or noise != expected_noise:
            raise RuntimeError(f"P11 common-bank mismatch for {cid}")
        ret[cid] = {"result": result, "noise": noise, "noise_sha256": sha256(folder / "noise_bank_hashes.json"), "status": "REUSED_P11_COMMON_BANK"}
        evidence = ACCEPT / "evidence/reused"
        evidence.mkdir(parents=True, exist_ok=True)
        shutil_target = evidence / f"{cid}_P11_result.json"
        shutil_target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (evidence / f"{cid}_P11_noise_hashes.json").write_text(json.dumps({"noise_sha256_by_batch": noise}, indent=2) + "\n", encoding="utf-8")
    return ret


def candidate_records(all_rows: list[dict], remaining: list[dict], registry: dict, historical: dict, runner, state: dict) -> list[dict]:
    entries = {r["candidate_id"]: r for r in all_rows}
    remaining_ids = {r["candidate_id"] for r in remaining}
    record_fields = ["candidate_order", "candidate_id", "strategy_membership", "weights", "weights_sum", "scale", "base_sha256", "expert_sha256s", "model_sha256", "model_state_sha256", "protocol", "seed", "samples", "fid", "merge_seconds", "generation_seconds", "fid_seconds", "evaluation_seconds", "noise_bank_sha256", "noise_hash_entries", "noise_match", "reuse_status", "new_images_generated", "gpu_uuid", "raw_result_json"]
    records: dict[str, dict] = {}
    expected_noise = json.loads((P11 / "runs/evaluations/scale_s0p0_P50_explore4992_seed20261109/noise_bank_hashes.json").read_text())["noise_sha256_by_batch"]
    history = historical_explorations(all_rows, expected_noise)
    for cid, entry in entries.items():
        if cid not in history:
            continue
        h = history[cid]
        r = h["result"]
        # P11 s=.75's P20 serialization hash differs; the parameter state equality audit allows direct reuse.
        historical_model_sha = r["model_sha256"]
        model_state_sha = ""
        old_reg = json.loads((P11 / "runs/merge_models/merge_registry.json").read_text())["ema"]
        scale_key = {"scale_s0": "0.0", "scale_s0.5": "0.5", "scale_s0.75": "0.75", "scale_s1": "1.0"}[cid]
        model_state_sha = old_reg[scale_key]["merged_state_sha256"]
        records[cid] = {"candidate_order": entry["candidate_order"], "candidate_id": cid, "strategy_membership": "1D+MD", "weights": entry["weights"], "weights_sum": entry["weights_sum"], "scale": entry["scale"], "base_sha256": EXPECTED_BASE, "expert_sha256s": ";".join(EXPECTED_EXPERTS), "model_sha256": historical_model_sha, "model_state_sha256": model_state_sha, "protocol": "P50 leading DDIM, 50 steps", "seed": EXPLORATION_SEED, "samples": EXPLORATION_COUNT, "fid": r["fid"], "merge_seconds": "NOT_RECORDED_HISTORICAL", "generation_seconds": r["generation_seconds"], "fid_seconds": r["fid_seconds"], "evaluation_seconds": float(r["generation_seconds"]) + float(r["fid_seconds"]), "noise_bank_sha256": h["noise_sha256"], "noise_hash_entries": len(h["noise"]), "noise_match": True, "reuse_status": "REUSED_P11_COMMON_BANK", "new_images_generated": 0, "gpu_uuid": r.get("gpu_before", {}).get("uuid", ""), "raw_result_json": str(P11 / "runs/evaluations" / r["task"] / "result.json")}
    write_csv(RESULTS_PATH, list(records.values()), record_fields)
    new_noise_audit = {"exploration_protocol": {"samples": EXPLORATION_COUNT, "batch_size": EXPLORATION_BATCH, "batches": EXPLORATION_COUNT // EXPLORATION_BATCH, "seed": EXPLORATION_SEED, "reference_noise_map_sha256": sha256(P11 / "runs/evaluations/scale_s0p0_P50_explore4992_seed20261109/noise_bank_hashes.json"), "all_four_historical_maps_equal": True}, "candidates": {}}
    for cid, hist in history.items():
        new_noise_audit["candidates"][cid] = {"noise_map_sha256": hist["noise_sha256"], "batch_count": len(hist["noise"]), "matches_historical_P11_common_bank": True, "source_result": hist["result"]["task"], "reuse_status": "REUSED_P11_COMMON_BANK"}
    for row in remaining:
        cid = row["candidate_id"]
        merged = registry["ema"][cid]
        prior_path = RUNS / "evaluations" / f"scale_s{cid.replace('.', 'p')}_P50_explore4992_seed{EXPLORATION_SEED}" / "result.json"
        # The P11 runner uses this same deterministic task naming rule.
        if not prior_path.is_file():
            complete_result = next((p for p in (RUNS / "evaluations").glob("*/result.json") if json.loads(p.read_text()).get("candidate_id") == cid and json.loads(p.read_text()).get("samples") == EXPLORATION_COUNT), None)
            if complete_result is not None:
                prior_path = complete_result
        if prior_path.is_file():
            result = json.loads(prior_path.read_text())
            if result.get("status") != "completed" or result.get("model_sha256") != merged["model_sha256"]:
                raise RuntimeError(f"Existing exploration result mismatches model/config for {cid}")
        else:
            log(f"START_EXPLORATION {cid} weights={row['weights']}")
            result = runner.run_evaluation("scale", cid, "P50", EXPLORATION_COUNT, EXPLORATION_SEED)
            result["candidate_id"] = cid
            result["merge_weights"] = json.loads(row["weights"])
            result["merge_weights_sum"] = float(row["weights_sum"])
            result["merge_model_state_sha256"] = merged["model_state_sha256"]
            result["merge_seconds"] = merged.get("merge_seconds", "NOT_RECORDED_RESUMED")
            prior_path = RUNS / "evaluations" / result["task"] / "result.json"
            write_json(prior_path, result)
        noise_path = Path(result["noise_hashes"])
        noise = json.loads(noise_path.read_text())["noise_sha256_by_batch"]
        matches = len(noise) == EXPLORATION_COUNT // EXPLORATION_BATCH and noise == expected_noise
        new_noise_audit["candidates"][cid] = {"noise_map_sha256": sha256(noise_path), "batch_count": len(noise), "matches_historical_P11_common_bank": matches, "result_json": str(prior_path)}
        if not matches:
            result["noise_pairing_status"] = "MISMATCH"
            write_json(prior_path, result)
            write_json(ACCEPT / "data/noise_pairing_audit.json", new_noise_audit)
            raise RuntimeError(f"Noise bank differs from frozen P11 bank for {cid}; stopping remaining candidates")
        result.update({"candidate_id": cid, "merge_weights": json.loads(row["weights"]), "merge_weights_sum": float(row["weights_sum"]), "merge_model_state_sha256": merged["model_state_sha256"], "merge_seconds": merged.get("merge_seconds", "NOT_RECORDED_RESUMED"), "noise_pairing_status": "EXACT_MATCH_P11_312_BATCH_BANK"})
        write_json(prior_path, result)
        records[cid] = {"candidate_order": row["candidate_order"], "candidate_id": cid, "strategy_membership": "1D+MD" if row["candidate_id"].startswith("scale_") else "MD", "weights": row["weights"], "weights_sum": row["weights_sum"], "scale": row.get("scale", ""), "base_sha256": EXPECTED_BASE, "expert_sha256s": ";".join(EXPECTED_EXPERTS), "model_sha256": result["model_sha256"], "model_state_sha256": merged["model_state_sha256"], "protocol": "P50 leading DDIM, 50 steps", "seed": EXPLORATION_SEED, "samples": EXPLORATION_COUNT, "fid": result["fid"], "merge_seconds": merged.get("merge_seconds", "NOT_RECORDED_RESUMED"), "generation_seconds": result["generation_seconds"], "fid_seconds": result["fid_seconds"], "evaluation_seconds": float(result["generation_seconds"]) + float(result["fid_seconds"]), "noise_bank_sha256": sha256(noise_path), "noise_hash_entries": len(noise), "noise_match": True, "reuse_status": "NEW_GPU4_EVALUATION", "new_images_generated": EXPLORATION_COUNT, "gpu_uuid": GPU_UUID, "raw_result_json": str(prior_path)}
        state["completed_explorations"] = sorted(set(state.get("completed_explorations", [])) | {cid})
        update_state(state, stage="EXPLORATION_IN_PROGRESS")
        ordered = [records[k] for k in sorted(records, key=lambda x: int(entries[x]["candidate_order"]))]
        write_csv(RESULTS_PATH, ordered, record_fields)
        write_json(ACCEPT / "data/noise_pairing_audit.json", new_noise_audit)
    ordered = [records[k] for k in sorted(records, key=lambda x: int(entries[x]["candidate_order"]))]
    if len(ordered) != 17 or any(not r["noise_match"] for r in ordered):
        raise RuntimeError("E3 screen incomplete or noise pairing failed")
    write_csv(RESULTS_PATH, ordered, record_fields)
    write_json(ACCEPT / "data/noise_pairing_audit.json", new_noise_audit)
    return ordered


def select_winners(all_rows: list[dict], results: list[dict]) -> dict:
    by_id = {r["candidate_id"]: r for r in results}
    order = {r["candidate_id"]: int(r["candidate_order"]) for r in all_rows}
    one_d = [r for r in all_rows if r["included_in_1d"] == "True"]
    multi = [r for r in all_rows if r["included_in_multidimensional"] == "True"]
    winner_1d = min((by_id[r["candidate_id"]] for r in one_d), key=lambda x: (float(x["fid"]), order[x["candidate_id"]]))
    winner_multi = min((by_id[r["candidate_id"]] for r in multi), key=lambda x: (float(x["fid"]), order[x["candidate_id"]]))
    selected = {"status": "SCREEN_WINNERS_LOCKED", "selection_rule": "minimum P50/4,992 FID within each frozen strategy; ties broken by candidate_order", "one_dimensional": {"candidate_id": winner_1d["candidate_id"], "weights": json.loads(winner_1d["weights"]), "exploration_fid": float(winner_1d["fid"])}, "multidimensional": {"candidate_id": winner_multi["candidate_id"], "weights": json.loads(winner_multi["weights"]), "exploration_fid": float(winner_multi["fid"])}, "same_candidate": winner_1d["candidate_id"] == winner_multi["candidate_id"]}
    write_json(ACCEPT / "data/selected_winners.json", selected)
    return selected


def p20_scale_result(scale: float) -> dict:
    data = json.loads((P20 / "data/p20_fid_scale_curve.json").read_text())
    return next(x for x in data["points"] if float(x["scale"]) == float(scale))


def p20_scale_model_path(scale: float) -> Path:
    paths = {
        0.0: ROOT / "deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/ema_diffusers/ddpm_ema_cifar10/unet/diffusion_pytorch_model.bin",
        0.25: P20_RUN / "runs/merges/scale_s0p25/diffusion_pytorch_model.bin",
        0.5: P11 / "runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin",
        0.75: P20_RUN / "runs/merges/scale_s0p75/diffusion_pytorch_model.bin",
        1.0: Path(json.loads((P10_RUN / "evaluation/ema_deme_equal_p50/result.json").read_text())["model_checkpoint"]),
    }
    return paths[float(scale)]


def strategy_confirmation_rows(selected: dict, results: list[dict], registry: dict, runner, state: dict) -> list[dict]:
    by_id = {r["candidate_id"]: r for r in results}
    winners = [("one_dimensional", selected["one_dimensional"]), ("multidimensional", selected["multidimensional"])]
    unique = {}
    for strategy, winner in winners:
        unique.setdefault(winner["candidate_id"], []).append(strategy)
    confirm_rows = []
    confirm_noise = json.loads((P20 / "evidence/p11_historical_noise_hashes.json").read_text())["noise_sha256_by_batch"]
    if len(confirm_noise) != CONFIRMATION_COUNT // CONFIRMATION_BATCH:
        raise RuntimeError("P20 confirmation bank length mismatch")
    for cid, strategies in unique.items():
        screened = by_id[cid]
        scale_text = next((r.get("scale", "") for r in read_csv(FROZEN / "data/e3_candidate_registry.csv") if r["candidate_id"] == cid), "")
        reused = None
        equivalence = None
        if scale_text:
            scale = float(scale_text)
            p20_point = p20_scale_result(scale)
            p20_model = p20_scale_model_path(scale)
            candidate_model = Path(screened["raw_result_json"])
            if candidate_model.suffix == ".json":
                raw = json.loads(candidate_model.read_text())
                model_path = Path(raw["model_checkpoint"])
            else:
                model_path = candidate_model
            if p20_model.is_file() and model_path.is_file():
                equivalence = compare_states(model_path, p20_model)
            if equivalence and equivalence.get("bitwise_equal"):
                original_path = Path(p20_point["original_result_json"])
                raw = json.loads(original_path.read_text())
                reused = {"fid": float(p20_point["fid"]), "result_json": str(original_path), "model_sha256": p20_point["model_checkpoint_sha256"], "noise_pairing": p20_point["noise_hash_pairing"], "status": p20_point["status"], "raw": raw}
        if reused:
            confirm_result = reused["raw"]
            model_sha = reused["model_sha256"]
            noise_info = reused["noise_pairing"]
            pairing_audit = json.loads((P20 / "evidence/historical_noise_bank_pairing.json").read_text())
            confirm_noise_match = "3125/3125" in str(noise_info) and pairing_audit.get("status") == "PASS" and pairing_audit.get("all_3125_hashes_identical") is True
            if not confirm_noise_match:
                raise RuntimeError(f"Existing 50K result lacks strict common-bank evidence for {cid}")
            generated = 0
            generation_seconds = confirm_result.get("generation_seconds", "NOT_RECORDED_HISTORICAL")
            fid_seconds = confirm_result.get("fid_seconds", "NOT_RECORDED_HISTORICAL")
            elapsed = confirm_result.get("elapsed_seconds", "NOT_RECORDED_HISTORICAL")
            source = reused["result_json"]
            status = "REUSED_P20_STRICT_STATE_AND_PROTOCOL"
        else:
            log(f"START_CONFIRMATION {cid} strategies={strategies} weights={screened['weights']}")
            r = runner.run_evaluation("scale", cid, "P50", CONFIRMATION_COUNT, CONFIRMATION_SEED)
            r["candidate_id"] = cid
            r["merge_weights"] = json.loads(screened["weights"])
            r["merge_weights_sum"] = float(screened["weights_sum"])
            r["selection_strategies"] = strategies
            raw_path = RUNS / "evaluations" / r["task"] / "result.json"
            confirm_map = json.loads(Path(r["noise_hashes"]).read_text())["noise_sha256_by_batch"]
            confirm_noise_match = len(confirm_map) == len(confirm_noise) and confirm_map == confirm_noise
            r["noise_pairing_status"] = "EXACT_MATCH_P20_COMMON_3125_BATCH_BANK" if confirm_noise_match else "MISMATCH"
            write_json(raw_path, r)
            if not confirm_noise_match:
                write_json(ACCEPT / "data/confirmation_noise_mismatch.json", {"candidate_id": cid, "noise_entries": len(confirm_map), "expected_entries": len(confirm_noise), "matches": False, "raw_result": str(raw_path)})
                raise RuntimeError(f"50K noise bank differs from P20 for {cid}; stopping confirmations")
            confirm_result = r
            model_sha = r["model_sha256"]
            generated = CONFIRMATION_COUNT
            generation_seconds = r["generation_seconds"]
            fid_seconds = r["fid_seconds"]
            elapsed = float(generation_seconds) + float(fid_seconds)
            source = str(raw_path)
            status = "NEW_GPU4_CONFIRMATION"
            state["completed_confirmations"] = sorted(set(state.get("completed_confirmations", [])) | {cid})
            update_state(state, stage="CONFIRMATION_IN_PROGRESS")
        row = {"candidate_id": cid, "strategies": ";".join(strategies), "weights": screened["weights"], "screen_samples": EXPLORATION_COUNT, "screen_seed": EXPLORATION_SEED, "screen_fid": screened["fid"], "confirmation_protocol": "P50 leading DDIM, 50 steps", "confirmation_samples": CONFIRMATION_COUNT, "confirmation_batch_size": CONFIRMATION_BATCH, "confirmation_seed": CONFIRMATION_SEED, "confirmation_fid": float(reused["fid"] if reused else confirm_result["fid"]), "model_sha256": model_sha, "model_state_equivalence_to_P20": json.dumps(equivalence, separators=(",", ":")) if equivalence else "not_applicable", "noise_bank_match": confirm_noise_match, "generation_seconds": generation_seconds, "fid_seconds": fid_seconds, "elapsed_seconds": elapsed, "new_images_generated": generated, "reuse_status": status, "source_result_json": source}
        confirm_rows.append(row)
        write_csv(CONFIRMATIONS_PATH, confirm_rows, list(row.keys()))
        log(f"CONFIRMATION_COMPLETE {cid} FID={row['confirmation_fid']:.9f} status={status}")
    write_json(ACCEPT / "data/strategy_confirmation_map.json", {strategy: next(r["candidate_id"] for r in confirm_rows if strategy in r["strategies"].split(";")) for strategy, _ in winners})
    return confirm_rows


def summary_and_report(all_rows: list[dict], results: list[dict], selected: dict, confirmations: list[dict], registry: dict) -> None:
    by_id = {r["candidate_id"]: r for r in results}
    confirm_for_strategy = {}
    for strategy, winner in (("one_dimensional", selected["one_dimensional"]), ("multidimensional", selected["multidimensional"])):
        confirm_for_strategy[strategy] = next(r for r in confirmations if strategy in r["strategies"].split(";"))
    def strategy_row(name: str, members: list[dict]) -> dict:
        chosen = min((by_id[r["candidate_id"]] for r in members), key=lambda x: (float(x["fid"]), int(x["candidate_order"])))
        ids = [r["candidate_id"] for r in members]
        new = [by_id[c] for c in ids if by_id[c]["reuse_status"] == "NEW_GPU4_EVALUATION"]
        reused = [by_id[c] for c in ids if by_id[c]["reuse_status"] == "REUSED_P11_COMMON_BANK"]
        eval_seconds = sum(float(by_id[c]["evaluation_seconds"]) for c in ids)
        new_eval_seconds = sum(float(r["evaluation_seconds"]) for r in new)
        new_merge_seconds = sum(float(r["merge_seconds"]) for r in new if str(r["merge_seconds"]).replace('.', '', 1).isdigit())
        confirm = confirm_for_strategy[name]
        return {"strategy": name, "candidate_count": len(ids), "exploration_logical_images": len(ids) * EXPLORATION_COUNT, "historically_reused_candidates": len(reused), "historically_reused_images": len(reused) * EXPLORATION_COUNT, "new_exploration_candidates": len(new), "new_exploration_images_this_round": sum(int(r["new_images_generated"]) for r in new), "best_candidate_id": chosen["candidate_id"], "best_weights": chosen["weights"], "best_exploration_fid_4992": float(chosen["fid"]), "screen_gpu_evaluation_seconds_including_reused_P11": eval_seconds, "new_screen_gpu_evaluation_seconds": new_eval_seconds, "new_merge_seconds": new_merge_seconds, "confirmation_fid_50000": confirm["confirmation_fid"], "confirmation_reuse_status": confirm["reuse_status"], "new_confirmation_images_this_round": int(confirm["new_images_generated"]), "new_confirmation_elapsed_seconds": confirm["elapsed_seconds"]}
    one_d = [r for r in all_rows if r["included_in_1d"] == "True"]
    multi = [r for r in all_rows if r["included_in_multidimensional"] == "True"]
    rows = [strategy_row("one_dimensional", one_d), strategy_row("multidimensional", multi)]
    # Unique incremental work is counted once despite the nested five-point grid.
    unique_new = [r for r in results if r["reuse_status"] == "NEW_GPU4_EVALUATION"]
    confirm_new = [r for r in confirmations if r["reuse_status"] == "NEW_GPU4_CONFIRMATION"]
    total = {"strategy": "UNIQUE_TOTAL_THIS_ROUND", "candidate_count": 13, "exploration_logical_images": 13 * EXPLORATION_COUNT, "historically_reused_candidates": 4, "historically_reused_images": 4 * EXPLORATION_COUNT, "new_exploration_candidates": len(unique_new), "new_exploration_images_this_round": sum(int(r["new_images_generated"]) for r in unique_new), "best_candidate_id": "strategy-specific; see rows above", "best_weights": "", "best_exploration_fid_4992": "", "screen_gpu_evaluation_seconds_including_reused_P11": sum(float(r["evaluation_seconds"]) for r in results), "new_screen_gpu_evaluation_seconds": sum(float(r["evaluation_seconds"]) for r in unique_new), "new_merge_seconds": sum(float(registry["ema"][r["candidate_id"]].get("merge_seconds", 0)) for r in unique_new), "confirmation_fid_50000": "strategy-specific; see rows above", "confirmation_reuse_status": "see confirmations.csv", "new_confirmation_images_this_round": sum(int(r["new_images_generated"]) for r in confirm_new), "new_confirmation_elapsed_seconds": sum(float(r["elapsed_seconds"]) for r in confirm_new if str(r["elapsed_seconds"]).replace('.', '', 1).isdigit())}
    write_csv(ACCEPT / "data/search_cost_summary.csv", rows + [total], list(total.keys()))
    # Editable SVG: fixed candidate order and cumulative measured generation+FID wall time.
    svg = make_cost_svg(all_rows, results)
    (ACCEPT / "figures/fid_vs_search_cost.svg").write_text(svg, encoding="utf-8")
    report = make_final_report(rows, total, selected, confirmations)
    (ACCEPT / "02_E3最终结果与结论.md").write_text(report, encoding="utf-8")
    state = json.loads(STATE_PATH.read_text())
    state.update({"status": "COMPLETE", "stage": "DELIVERABLES_READY_FOR_FINAL_PACKAGING", "finished_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "exploration_candidates_complete": 17, "new_exploration_candidates_this_round": len(unique_new), "new_exploration_images": sum(int(r["new_images_generated"]) for r in unique_new), "confirmations_complete": len(confirmations), "new_confirmation_images": sum(int(r["new_images_generated"]) for r in confirm_new)})
    write_json(STATE_PATH, state)


def make_cost_svg(all_rows: list[dict], results: list[dict]) -> str:
    by_id = {r["candidate_id"]: r for r in results}
    groups = [
        ("1D scale grid", [r for r in all_rows if r["included_in_1d"] == "True"], "#277da1"),
        ("17-point restricted multidimensional set", [r for r in all_rows if r["included_in_multidimensional"] == "True"], "#c66b32"),
    ]
    W,H=1100,660
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>', '<text x="30" y="35" font-family="Arial" font-size="21" font-weight="bold" fill="#182238">E3 exploration: best-so-far FID vs cumulative GPU evaluation time</text>']
    for gi,(label,members,color) in enumerate(groups):
        top=80+gi*275; left=110; plot_w=900; plot_h=195
        candidates=sorted(members,key=lambda x:int(x["candidate_order"]))
        cumulative=0.0; best=float('inf'); pts=[]; max_x=sum(float(by_id[r["candidate_id"]]["evaluation_seconds"]) for r in candidates) or 1
        fids=[float(by_id[r["candidate_id"]]["fid"]) for r in candidates]
        ymin=min(fids)-0.3; ymax=max(fids)+0.3
        out.append(f'<text x="{left}" y="{top}" font-family="Arial" font-size="16" font-weight="bold" fill="#182238">{label}</text>')
        for tick in range(5):
            val=ymin+(ymax-ymin)*tick/4
            y=top+35+plot_h*(ymax-val)/(ymax-ymin)
            out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#e5e7eb"/>')
            out.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" fill="#475467">{val:.2f}</text>')
        for idx,c in enumerate(candidates,1):
            r=by_id[c["candidate_id"]]
            cumulative+=float(r["evaluation_seconds"])
            best=min(best,float(r["fid"]))
            x=left+plot_w*cumulative/max_x
            y=top+35+plot_h*(ymax-best)/(ymax-ymin)
            pts.append((x,y))
            yy=top+35+plot_h*(ymax-float(r["fid"]))/(ymax-ymin)
            out.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="4" fill="{color}" opacity="0.38"/>')
            out.append(f'<text x="{x:.1f}" y="{yy-7:.1f}" text-anchor="middle" font-family="Arial" font-size="9" fill="{color}">{idx}</text>')
        out.append('<polyline points="'+' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)+f'" fill="none" stroke="{color}" stroke-width="3"/>')
        for x,y in pts: out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        out.append(f'<line x1="{left}" y1="{top+35+plot_h}" x2="{left+plot_w}" y2="{top+35+plot_h}" stroke="#667085"/>')
        out.append(f'<text x="{left+plot_w/2}" y="{top+35+plot_h+20}" text-anchor="middle" font-family="Arial" font-size="12" fill="#344054">cumulative generation + FID seconds (CPU merge time shown separately)</text>')
    out.append('<text x="20" y="365" transform="rotate(-90 20 365)" text-anchor="middle" font-family="Arial" font-size="12" fill="#344054">best-so-far FID ↓</text>')
    out.append('<text x="30" y="645" font-family="Arial" font-size="11" fill="#475467">Frozen candidate order; shared P11 results are reused. Historical merge wall times were not recorded; new merge times appear in search_cost_summary.csv.</text>')
    out.append('</svg>')
    return '\n'.join(out)


def make_final_report(rows: list[dict], total: dict, selected: dict, confirmations: list[dict]) -> str:
    one=rows[0]; multi=rows[1]
    delta=float(multi["best_exploration_fid_4992"])-float(one["best_exploration_fid_4992"])
    confirm_map={name:next(r for r in confirmations if name in r["strategies"].split(";")) for name in ("one_dimensional","multidimensional")}
    return f'''# 02｜E3最终结果与结论

状态：**COMPLETE**。搜索范围限于上一轮预先锁定的17点；本轮对s=0.25及12个非均匀transfer候选完成探索，s=0.75复用通过逐tensor核验的P11结果。确认评价仅针对两个screen winner，且严格复用已有50K结果或在物理GPU4完成新评价。

## 最终策略结果

| 搜索策略 | 候选数 | 探索FID-4992最佳 | 权重 | 50K确认FID | 确认来源 | 本轮新增探索图像 | 本轮新增确认图像 |
|---|---:|---:|---|---:|---|---:|---:|
| 一维固定相对权重 | {one['candidate_count']} | {float(one['best_exploration_fid_4992']):.9f} | `{one['best_weights']}` | {float(one['confirmation_fid_50000']):.9f} | {one['confirmation_reuse_status']} | {one['new_exploration_images_this_round']} | {one['new_confirmation_images_this_round']} |
| 受限17点多维集合 | {multi['candidate_count']} | {float(multi['best_exploration_fid_4992']):.9f} | `{multi['best_weights']}` | {float(multi['confirmation_fid_50000']):.9f} | {multi['confirmation_reuse_status']} | {multi['new_exploration_images_this_round']} | {multi['new_confirmation_images_this_round']} |

一维与多维screen winner探索FID差（多维减一维）为 **{delta:+.9f}**。探索FID用于相同4,992张噪声配对下选择候选；50K结果是独立确认尺度，二者绝对值不直接混比。以50K确认比较，低FID策略胜者为 **{'一维固定相对权重' if float(one['confirmation_fid_50000']) < float(multi['confirmation_fid_50000']) else '受限17点多维集合' if float(multi['confirmation_fid_50000']) < float(one['confirmation_fid_50000']) else '两者相同'}**。

## 搜索成本

| 策略 | 逻辑候选探索图像数 | 历史复用候选/图像 | 本轮新探索候选/图像 | 同bank生成+FID秒（含历史复用） | 本轮新生成+FID秒 | 本轮CPU合并秒 |
|---|---:|---:|---:|---:|---:|---:|
| 一维 | {one['exploration_logical_images']} | {one['historically_reused_candidates']} / {one['historically_reused_images']} | {one['new_exploration_candidates']} / {one['new_exploration_images_this_round']} | {float(one['screen_gpu_evaluation_seconds_including_reused_P11']):.2f} | {float(one['new_screen_gpu_evaluation_seconds']):.2f} | {float(one['new_merge_seconds']):.2f} |
| 受限多维 | {multi['exploration_logical_images']} | {multi['historically_reused_candidates']} / {multi['historically_reused_images']} | {multi['new_exploration_candidates']} / {multi['new_exploration_images_this_round']} | {float(multi['screen_gpu_evaluation_seconds_including_reused_P11']):.2f} | {float(multi['new_screen_gpu_evaluation_seconds']):.2f} | {float(multi['new_merge_seconds']):.2f} |
| 本轮唯一新增工作 | {total['exploration_logical_images']} | {total['historically_reused_candidates']} / {total['historically_reused_images']} | {total['new_exploration_candidates']} / {total['new_exploration_images_this_round']} | {float(total['screen_gpu_evaluation_seconds_including_reused_P11']):.2f} | {float(total['new_screen_gpu_evaluation_seconds']):.2f} | {float(total['new_merge_seconds']):.2f} |

两策略共享尺度候选，因此策略行的逻辑成本有重叠；“本轮唯一新增工作”对每个新候选只计一次。新的50K确认成本单列：共新增{total['new_confirmation_images_this_round']}张图，实测elapsed秒合计{total['new_confirmation_elapsed_seconds']}；完整逐winner记录见[`data/confirmations.csv`](data/confirmations.csv)。P11历史合并时间没有登记，本报告不推算；GPU生成/FID和本轮CPU合并分开报告。候选级权重、身份、seed、样本数、噪声配对、耗时和复用状态见[`data/results.csv`](data/results.csv)。

## 噪声配对与模型身份

- 探索协议：P50 leading DDIM、50步、batch size 16、4,992张、seed `20261109`；每批使用`seed + batch_index`。本轮13个候选各自312批噪声SHA均与P11固定探索bank逐项匹配。P11四个历史scale结果也使用同一312批噪声映射。
- 确认协议：P50 leading DDIM、50步、50,000张、batch size 16、seed `20261024`。新确认的3,125批噪声须与P20历史共同bank逐项匹配；复用确认逐项核查模型state与P50 reference/protocol。
- 所有模型以P10 VainF EMA base及四支原始20K EMA专家生成，base与四个expert SHA见`data/frozen_execution_plan.json`及`runs/merge_models/merge_registry.json`。合并按冻结权重调用P06官方`TaskVector.learn_addition`，每个新模型保存合并公式误差。
- s=0.75两个checkpoint文件SHA不同（P11 `{json.loads((ACCEPT / 'data/s075_identity_audit.json').read_text())['P11_model_sha256']}`；P20 `{json.loads((ACCEPT / 'data/s075_identity_audit.json').read_text())['P20_model_sha256']}`），但337个state tensor逐元素相同，最大绝对差为0；故直接复用P11的4,992结果，没有额外补跑。

## 解释范围

本轮只报告固定17点网格上的筛选结果。受限多维集合包含固定一维锚点和等权邻域12个预设转移，不代表DeMe原作者完整权重空间搜索。未执行新的E2机制干预，也未运行训练；P5已执行的系数transfer控制与未执行的B0/B1 factorial计划已在[`01_纠正与身份核对.md`](01_纠正与身份核对.md)分开澄清。

实验在两个策略完成screen及各自50K确认后停止；没有扩大搜索。
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    lock = lock_pipeline()
    RUNS.mkdir(parents=True, exist_ok=True)
    gpu = physical_gpu_status()
    if gpu["uuid"] != GPU_UUID:
        raise RuntimeError(f"GPU4 UUID mismatch: {gpu}")
    all_rows, remaining, registry_sha = frozen_candidates()
    plan = make_or_check_plan(all_rows, remaining, registry_sha)
    if args.preflight_only:
        log(f"PREFLIGHT_ONLY_PASS; plan_sha256={sha256(PLAN_PATH)}; no model merges or evaluations started")
        lock.close()
        return
    state = get_state()
    log(f"PREFLIGHT_PASS physical_gpu=4 uuid={GPU_UUID} visible_cuda_devices={torch.cuda.device_count()} memory_free_mib={gpu['memory_free_mib']}")
    registry, ev = merge_all(remaining, state)
    # The sampler copy sees only this run's registry and writes only under the new task directory.
    runner = import_module("gpu4_p50_sampler", GPU4_SAMPLER)
    runner.P11_RUN = RUNS
    runner.ev.RUN_ROOT = RUNS
    runner.ev.EVAL_ROOT = RUNS / "evaluations"
    runner.ev.MODEL_DIR = EMA_BASE
    runner.ev.GPU_UUID = GPU_UUID
    expected_noise = json.loads((P11 / "runs/evaluations/scale_s0p0_P50_explore4992_seed20261109/noise_bank_hashes.json").read_text())["noise_sha256_by_batch"]
    history = historical_explorations(all_rows, expected_noise)
    records = candidate_records(all_rows, remaining, registry, history, runner, state)
    update_state(state, stage="EXPLORATION_COMPLETE")
    selected = select_winners(all_rows, records)
    confirmations = strategy_confirmation_rows(selected, records, registry, runner, state)
    update_state(state, stage="CONFIRMATIONS_COMPLETE")
    summary_and_report(all_rows, records, selected, confirmations, registry)
    log("PIPELINE_COMPLETE; no further candidates or stages scheduled")
    lock.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        try:
            state = json.loads(STATE_PATH.read_text()) if STATE_PATH.is_file() else {}
            state.update({"status": "FAILED_RETAINED_FOR_RESUME", "last_error": f"{type(exc).__name__}: {exc}", "failed_local": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            write_json(STATE_PATH, state)
        except Exception:
            pass
        raise
