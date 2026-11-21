#!/usr/bin/env python3
"""Read-only validation of the existing P20 s=0.25 sample set before FID recovery."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

from PIL import Image

import p20_common as c

FINAL = c.ROOT / "deliverables/DEME_P20_FINAL_ACCEPTANCE_20261121"
CELL = c.OUT / "runs/evaluations/scale_s0p25_P50_confirm50000_seed20261024"
SAMPLE_DIR = CELL / "samples"
EXPECTED_MODEL_SHA = "9aa7796b01fc006e510923cb0d47e54a9b545657041c17ff2a0a4e33c975bd8b"
EXPECTED_REF_SHA = "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043"
OLD_FAILURE = CELL / "failure.json"
OLD_INVOCATION = CELL / "fid_invocation.json"
OLD_PARTIAL_ZIP = c.ROOT / "deliverables/DEME_P20_MERGE_SCALE_ABLATION_FAIL_STOP_20261120.zip"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    cfg = c.load_json(CELL / "config.json")
    merge = c.load_json(c.OUT / "data/stage1_merge_audit.json")
    stage0 = c.load_json(c.OUT / "data/stage0_audit.json")
    stage2 = c.load_json(c.OUT / "data/stage2_forward_gate.json")
    old_failure = c.load_json(OLD_FAILURE)
    old_invocation = c.load_json(OLD_INVOCATION)
    old_status = c.load_json(c.OUT / "STATUS.json")

    model_path = c.OUT / "runs/merges/scale_s0p25/diffusion_pytorch_model.bin"
    model_sha = sha256_file(model_path)
    require(model_sha == EXPECTED_MODEL_SHA, f"s=0.25 model SHA mismatch: {model_sha}")
    require(merge["new_s0p25"]["model_sha256"] == EXPECTED_MODEL_SHA,
            "Stage 1 merge audit names a different s=0.25 model")
    require(cfg.get("scale") == 0.25 and cfg.get("model_sha256") == EXPECTED_MODEL_SHA,
            "P20 cell config does not identify the requested s=0.25 model")
    require(cfg.get("samples") == c.SAMPLES and cfg.get("batch_size") == c.BATCH
            and cfg.get("batches") == c.BATCHES and cfg.get("seed") == c.SEED,
            "P20 cell sampling dimensions or seed differ from preregistration")
    require(stage0.get("status") == "PASS" and stage1_status(merge)
            and stage2.get("status") == "PASS", "Original P20 model identity/gates are not PASS")

    require(old_failure.get("status") == "FAIL_STOP_FID_PATH"
            and old_invocation.get("status") == "FAILED_NO_SCORE"
            and old_invocation.get("attempt") == 1
            and old_invocation.get("retry_forbidden") is True,
            "The original failed invocation record is absent or inconsistent")
    require(old_status.get("status") == "PARTIAL_FAIL_STOP",
            "Original P20 terminal state was changed or is not the preserved partial fail-stop")

    names = sorted(path.name for path in SAMPLE_DIR.glob("*.png"))
    expected_names = [f"sample_{index:05d}.png" for index in range(c.SAMPLES)]
    require(names == expected_names, f"PNG file set mismatch: found {len(names)}")
    require(not list(SAMPLE_DIR.glob("*.png.tmp")), "Temporary PNG files exist")

    noise_doc = c.load_json(CELL / "noise_bank_hashes.json")
    noise = {str(k): str(v) for k, v in noise_doc["noise_sha256_by_batch"].items()}
    historical_noise_doc = c.load_json(c.P11_NOISE)
    historical_noise = {str(k): str(v) for k, v in historical_noise_doc["noise_sha256_by_batch"].items()}
    require(len(noise) == c.BATCHES and set(noise) == {str(i) for i in range(c.BATCHES)},
            "s=0.25 P20 noise map does not contain exactly 3125 batches")
    require(noise == historical_noise, "s=0.25 P20 noise map differs from historical P11 bank")
    require(c.sha256_json(noise) == old_invocation["noise_map_sha256"],
            "Noise map JSON digest differs from original invocation record")

    marker_paths = sorted(SAMPLE_DIR.glob("batch_*.complete"))
    require(len(marker_paths) == c.BATCHES, f"Expected 3125 batch markers, found {len(marker_paths)}")
    for index, path in enumerate(marker_paths):
        require(path.name == f"batch_{index:05d}.complete", f"Unexpected marker order/name: {path.name}")
        require(path.read_text(encoding="utf-8") == f"batch={index} seed={c.SEED + index}\n",
                f"Batch marker content mismatch at {index}")

    ledger_path = CELL / "batch_artifacts.jsonl"
    ledger_digest = hashlib.sha256()
    image_manifest_digest = hashlib.sha256()
    ledger_rows = 0
    with ledger_path.open("r", encoding="utf-8") as ledger:
        for line_no, line in enumerate(ledger):
            row = json.loads(line)
            batch = line_no
            require(row.get("batch") == batch and row.get("seed") == c.SEED + batch,
                    f"Batch ledger sequence/seed mismatch at row {line_no}")
            require(row.get("noise_sha256") == noise.get(str(batch)),
                    f"Batch ledger/noise map mismatch at {batch}")
            require(row.get("gpu_uuid", "").startswith("GPU-"), f"GPU identity missing at batch {batch}")
            images = row.get("images", [])
            require(len(images) == c.BATCH, f"Expected 16 artifact entries in batch {batch}")
            for offset, item in enumerate(images):
                index = batch * c.BATCH + offset
                expected_name = f"sample_{index:05d}.png"
                require(item.get("name") == expected_name, f"Artifact name/order mismatch: {expected_name}")
                path = SAMPLE_DIR / expected_name
                actual_sha = sha256_file(path)
                actual_bytes = path.stat().st_size
                require(item.get("sha256") == actual_sha and item.get("bytes") == actual_bytes,
                        f"Image SHA/size differs from batch artifact: {expected_name}")
                with Image.open(path) as image:
                    image.load()
                    require(image.format == "PNG" and image.mode == "RGB"
                            and image.size == (32, 32),
                            f"Image format/mode/size mismatch: {expected_name}")
                require(item.get("format") == "PNG" and item.get("mode") == "RGB"
                        and item.get("size") == [32, 32],
                        f"Artifact metadata mismatch: {expected_name}")
                image_manifest_digest.update(
                    f"{expected_name}\0{actual_sha}\0{actual_bytes}\n".encode("ascii")
                )
            ledger_digest.update(line.encode("utf-8"))
            ledger_rows += 1
    require(ledger_rows == c.BATCHES, f"Expected 3125 ledger rows, found {ledger_rows}")

    reference_sha = sha256_file(c.REFERENCE)
    require(reference_sha == EXPECTED_REF_SHA, f"FID reference SHA mismatch: {reference_sha}")
    inception = c.load_json(c.OUT / "data/fid_inception_weight.json")
    inception_path = Path(inception["p20_copy"]["path"])
    inception_sha = sha256_file(inception_path)
    require(inception_sha == inception["p20_copy"]["expected_sha256"],
            "Cached pytorch-fid Inception weights differ from pinned P20 evidence")

    helper_source = c.P10_MERGE_HELPER.read_text(encoding="utf-8")
    require(re.search(r"^FID_BATCH\s*=\s*32\s*$", helper_source, re.MULTILINE) is not None,
            "Pinned historical FID helper no longer declares FID_BATCH=32")
    require("device, num_workers=2" in helper_source,
            "Pinned historical FID helper no longer uses DataLoader num_workers=2")
    fid_version = importlib.metadata.version("pytorch-fid")
    require(fid_version == "0.3.0", f"Expected pytorch-fid==0.3.0, found {fid_version}")

    partial_zip_sha = sha256_file(OLD_PARTIAL_ZIP)
    partial_sidecar = OLD_PARTIAL_ZIP.with_suffix(OLD_PARTIAL_ZIP.suffix + ".sha256")
    expected_partial_sha = partial_sidecar.read_text(encoding="utf-8").split()[0]
    require(partial_zip_sha == expected_partial_sha
            == "3c62e64c466bcfbff50139794f0ab6ee256b34a85b12ca29a0b4d39eea9a6750",
            "Original P20 partial fail-stop ZIP changed")

    result = {
        "status": "PASS_READY_FOR_SINGLE_FID_RECOVERY",
        "completed_utc": c.utc_now(),
        "scope": "read-only validation; no image generation or FID call",
        "images": {
            "count": len(names), "name_sequence": "sample_00000.png..sample_49999.png",
            "fully_decoded": True, "format": "PNG", "mode": "RGB", "size": [32, 32],
            "batch_markers": len(marker_paths), "artifact_rows": ledger_rows,
            "noise_batches": len(noise), "noise_matching_P11": c.BATCHES,
            "noise_map_sha256": c.sha256_json(noise),
            "batch_artifacts_sha256": ledger_digest.hexdigest(),
            "ordered_image_manifest_sha256": image_manifest_digest.hexdigest(),
        },
        "model": {"path": str(model_path), "sha256": model_sha,
                  "expected_sha256": EXPECTED_MODEL_SHA, "matches": True},
        "fid_protocol": {
            "implementation": f"pytorch-fid=={fid_version}",
            "feature": "InceptionV3 pool3/2048D", "batch_size": 32,
            "num_workers": 2, "reference": str(c.REFERENCE), "reference_sha256": reference_sha,
            "inception_weights": str(inception_path), "inception_sha256": inception_sha,
        },
        "preserved_original_failure": {
            "failure_json_sha256": sha256_file(OLD_FAILURE),
            "failed_invocation_sha256": sha256_file(OLD_INVOCATION),
            "failure_status": old_failure["status"],
            "invocation_status": old_invocation["status"],
            "original_partial_zip_sha256": partial_zip_sha,
        },
        "source_audits": {
            "stage0": c.file_record(c.OUT / "data/stage0_audit.json"),
            "stage1": c.file_record(c.OUT / "data/stage1_merge_audit.json"),
            "stage2": c.file_record(c.OUT / "data/stage2_forward_gate.json"),
            "p11_noise_bank": c.file_record(c.P11_NOISE),
        },
        "new_recovery_invocation_exists": False,
    }
    output = FINAL / "data/s025_readonly_preflight.json"
    c.atomic_json(output, result)
    print(json.dumps({"status": result["status"], "images": len(names),
                      "markers": len(marker_paths), "artifact_rows": ledger_rows,
                      "noise_matches": c.BATCHES, "model_sha256": model_sha,
                      "reference_sha256": reference_sha,
                      "preflight_json": str(output)}, sort_keys=True))
    return 0


def stage1_status(merge: dict) -> bool:
    return merge.get("status") == "PASS_CPU_MERGES_GPU_FORWARD_PENDING"


if __name__ == "__main__":
    raise SystemExit(main())
