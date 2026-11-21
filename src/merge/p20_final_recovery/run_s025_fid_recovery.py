#!/usr/bin/env python3
"""Run exactly one historical-helper FID call on the already verified P20 s=.25 PNGs."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

FINAL = Path("/raid/huanghonglin/workspace/Generative/deliverables/DEME_P20_FINAL_ACCEPTANCE_20261121")
TMP = Path("/dev/shm/p20_tmp")
TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)

import p20_common as c

sys.path.insert(0, str(c.PATCHED))
import torch


CELL = c.OUT / "runs/evaluations/scale_s0p25_P50_confirm50000_seed20261024"
SAMPLE_DIR = CELL / "samples"
INVOCATION_PATH = FINAL / "results/s025_fid_invocation.json"
RESULT_PATH = FINAL / "results/s025_fid_raw_result.json"
ERROR_PATH = FINAL / "results/s025_fid_failure.json"
EXPECTED_MODEL_SHA = "9aa7796b01fc006e510923cb0d47e54a9b545657041c17ff2a0a4e33c975bd8b"
EXPECTED_REF_SHA = "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043"
P11_PATH = c.P11_SAMPLER


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import pinned helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    preflight = c.load_json(FINAL / "data/s025_readonly_preflight.json")
    require(preflight.get("status") == "PASS_READY_FOR_SINGLE_FID_RECOVERY",
            "Read-only sample/model/noise preflight did not pass")
    require(not INVOCATION_PATH.exists() and not RESULT_PATH.exists(),
            "Recovery invocation already exists; refusing any second call")
    require(c.sha256_file(c.OUT / "data/stage1_merge_audit.json")
            == preflight["source_audits"]["stage1"]["sha256"],
            "Original P20 merge audit changed after sample preflight")
    model_path = c.OUT / "runs/merges/scale_s0p25/diffusion_pytorch_model.bin"
    require(c.sha256_file(model_path) == EXPECTED_MODEL_SHA, "s=0.25 checkpoint SHA changed")
    require(c.sha256_file(c.REFERENCE) == EXPECTED_REF_SHA, "FID reference SHA changed")
    require(c.sha256_file(CELL / "failure.json")
            == preflight["preserved_original_failure"]["failure_json_sha256"],
            "Original P20 failure evidence changed")
    require(c.sha256_file(CELL / "fid_invocation.json")
            == preflight["preserved_original_failure"]["failed_invocation_sha256"],
            "Original P20 failed invocation changed")

    selected_gpu = c.active_gpu_uuid()
    while True:
        gpu = c.gpu_snapshot_for(selected_gpu)
        if c.gpu_start_allowed(gpu, min_free_mib=4000):
            break
        print(json.dumps({"status": "WAITING_FOR_AUTHORIZED_GPU", "gpu": gpu,
                          "updated_utc": c.utc_now()}, sort_keys=True), flush=True)
        time.sleep(30)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Recovery must see exactly one selected CUDA device")
    require(torch.cuda.get_device_name(0) == c.GPU_NAME, "Selected device is not the P20 V100")

    p11 = module_from_path("p20_s025_recovery_p11_sampler", P11_PATH)
    p11.GPU_UUID = selected_gpu
    p11.ev.GPU_UUID = selected_gpu
    p11.REFERENCE = c.REFERENCE
    p11.ev.REFERENCE = c.REFERENCE
    ref_sha = c.sha256_file(c.REFERENCE)
    require(ref_sha == EXPECTED_REF_SHA, "Pinned FID reference does not match expected SHA")
    reference_mean, reference_cov = p11.load_reference()
    device = torch.device("cuda:0")

    from pytorch_fid.inception import InceptionV3
    helper_source = c.P10_MERGE_HELPER.read_text(encoding="utf-8")
    require(p11.ev.FID_BATCH == 32 and p11.ev.FID_DIMS == 2048,
            "Pinned historical helper FID batch/dimension changed")
    require("device, num_workers=2" in helper_source,
            "Pinned historical helper no longer uses num_workers=2")
    require(InceptionV3.BLOCK_INDEX_BY_DIM[2048] == 3,
            "Pinned InceptionV3 pool3 block index changed")
    require(len(list(SAMPLE_DIR.glob("sample_*.png"))) == c.SAMPLES,
            "Sample count changed after the read-only preflight")

    gpu_before = c.gpu_snapshot_for(selected_gpu)
    require(c.gpu_start_allowed(gpu_before, min_free_mib=4000),
            f"GPU left the authorized start envelope before FID: {gpu_before}")
    require(str(TMP) == os.environ["TMPDIR"] and tempfile.gettempdir() == str(TMP),
            "Short multiprocessing temporary path was not set")
    require(len(str(TMP / "pymp-xxxxxxxx" / "listener-xxxxxxxx")) < 100,
            "Temporary Unix socket prefix is not safely short")

    invocation = {
        "status": "STARTED",
        "task": "P20 s=0.25 FID technical completion",
        "scale": 0.25,
        "recovery_call_number_for_cell": 1,
        "prior_failed_call_preserved": str(CELL / "fid_invocation.json"),
        "prior_failed_call_status": "FAILED_NO_SCORE",
        "model_sha256": EXPECTED_MODEL_SHA,
        "sample_count": c.SAMPLES,
        "sample_ledger_rows": c.BATCHES,
        "noise_map_sha256": preflight["images"]["noise_map_sha256"],
        "reference_sha256": ref_sha,
        "fid_implementation": "pytorch-fid==0.3.0; InceptionV3 pool3/2048D",
        "fid_batch_size": 32,
        "num_workers": 2,
        "fid_helper_path": str(c.P10_MERGE_HELPER),
        "fid_helper_sha256": c.sha256_file(c.P10_MERGE_HELPER),
        "temporary_directory": str(TMP),
        "temporary_directory_path_length": len(str(TMP)),
        "started_utc": c.utc_now(),
        "attempt": 1,
        "gpu_before_fid": gpu_before,
    }
    atomic_json(INVOCATION_PATH, invocation)
    print(json.dumps({"event": "FID_CALL_BEGIN", "scale": 0.25,
                      "temporary_directory": str(TMP), "gpu": selected_gpu,
                      "updated_utc": c.utc_now()}, sort_keys=True), flush=True)
    started = time.time()
    try:
        # Exactly one call to the historical P10/P11 FID helper; no images are generated here.
        fid = float(p11.ev.fid_for_samples(SAMPLE_DIR, reference_mean, reference_cov, device))
        elapsed = time.time() - started
        require(torch.isfinite(torch.tensor(fid)).item(), f"FID is not finite: {fid}")
        gpu_after = c.gpu_snapshot_for(selected_gpu)
        invocation.update({"status": "COMPLETE", "fid": fid,
                           "completed_utc": c.utc_now(), "elapsed_seconds": elapsed,
                           "gpu_after_fid": gpu_after})
        atomic_json(INVOCATION_PATH, invocation)
        result = {
            "status": "completed",
            "task": "P20 s=0.25 FID technical completion",
            "historical_p20_cell": "scale_s0p25_P50_confirm50000_seed20261024",
            "scale": 0.25,
            "merge_weights": [0.0625] * 4,
            "protocol": "P50 leading 50-step DDIM; epsilon; eta=0",
            "samples": c.SAMPLES,
            "batch_size": 16,
            "seed": c.SEED,
            "model_checkpoint": str(model_path),
            "model_sha256": EXPECTED_MODEL_SHA,
            "p10_ema_base_sha256": c.EXPECTED_BASE_SHA,
            "expert_sha256": c.EXPECTED_EXPERT_SHA,
            "scheduler_config_sha256": c.EXPECTED_SCHEDULER_SHA,
            "fid_reference": str(c.REFERENCE),
            "fid_reference_sha256": ref_sha,
            "fid_implementation": "pytorch-fid==0.3.0; InceptionV3 pool3/2048D",
            "fid_batch_size": 32,
            "num_workers": 2,
            "noise_hash_count": c.BATCHES,
            "noise_matching_batches": c.BATCHES,
            "noise_map_sha256": invocation["noise_map_sha256"],
            "sample_manifest_sha256": preflight["images"]["ordered_image_manifest_sha256"],
            "fid_helper_sha256": invocation["fid_helper_sha256"],
            "p11_sampler_sha256": c.EXPECTED_P11_SAMPLER_SHA,
            "fid": fid,
            "fid_seconds": elapsed,
            "recovery_temporary_directory": str(TMP),
            "recovery_call_number_for_cell": 1,
            "original_p20_call_status": "FAILED_NO_SCORE; preserved unchanged",
            "optimizer_updates": 0,
            "P100_calls": 0,
            "P21_started": False,
            "completed_utc": c.utc_now(),
        }
        atomic_json(RESULT_PATH, result)
        print(json.dumps({"event": "FID_CALL_COMPLETE", "scale": 0.25,
                          "fid": fid, "elapsed_seconds": elapsed,
                          "result": str(RESULT_PATH)}, sort_keys=True), flush=True)
        return 0
    except BaseException as error:
        failure = {
            "status": "FAILED_NO_SCORE",
            "failed_utc": c.utc_now(),
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "attempt": 1,
            "retry_forbidden": True,
        }
        invocation.update({"status": "FAILED_NO_SCORE", "failed_utc": c.utc_now(),
                           "failure_type": type(error).__name__, "failure": str(error),
                           "score_produced": False, "retry_forbidden": True})
        atomic_json(INVOCATION_PATH, invocation)
        atomic_json(ERROR_PATH, failure)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
