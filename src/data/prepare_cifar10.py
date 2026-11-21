#!/usr/bin/env python3
"""Download the pinned UofT CS CIFAR-10 train parquet and export imagefolder."""

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets" / "cifar10"
REPO_ID = "uoft-cs/cifar10"
REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
PARQUET_PATH = "plain_text/train-00000-of-00001.parquet"
EXPECTED_HUB_FILE_OID = "f7a90262c7e6d4e1c9445f4a8d2da2e93e318b2d"
EXPECTED_SHA256 = "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883"
EXPECTED_SIZE = 119705255
OUTPUT_DIR = ASSET_DIR / "cifar10_imagefolder_train"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_extension(data: bytes) -> str:
    from io import BytesIO

    with Image.open(BytesIO(data)) as image:
        fmt = (image.format or "").upper()
    extensions = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp"}
    if fmt not in extensions:
        raise ValueError(f"Unsupported source image format: {fmt!r}")
    return extensions[fmt]


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    source_dir = ASSET_DIR / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    local_parquet = source_dir / PARQUET_PATH
    local_parquet.parent.mkdir(parents=True, exist_ok=True)
    if not local_parquet.exists():
        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=PARQUET_PATH,
            revision=REVISION,
            local_dir=str(source_dir),
        )
        local_parquet = Path(downloaded)
    if local_parquet.stat().st_size != EXPECTED_SIZE:
        raise ValueError(
            f"Unexpected parquet size {local_parquet.stat().st_size}; expected {EXPECTED_SIZE}"
        )
    observed_sha256 = sha256(local_parquet)
    if observed_sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"Parquet SHA-256 mismatch: {observed_sha256} != {EXPECTED_SHA256}"
        )
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite prepared dataset: {OUTPUT_DIR}")

    staging = ASSET_DIR / ".cifar10_imagefolder_train.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    parquet = pq.ParquetFile(str(local_parquet))
    if parquet.metadata.num_rows != 50000:
        raise ValueError(f"Expected 50000 train rows, found {parquet.metadata.num_rows}")
    labels = Counter()
    rows = 0
    metadata_path = staging / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as metadata:
        for batch in parquet.iter_batches(batch_size=256, columns=["img", "label"]):
            for record in batch.to_pylist():
                img = record["img"]
                payload = img.get("bytes") if isinstance(img, dict) else img
                if not isinstance(payload, (bytes, bytearray)):
                    raise ValueError(f"Missing encoded image bytes at row {rows}")
                from io import BytesIO

                with Image.open(BytesIO(payload)) as image:
                    if image.size != (32, 32) or image.mode != "RGB":
                        raise ValueError(
                            f"CIFAR-10 row {rows} has size/mode {image.size}/{image.mode}"
                        )
                    image.verify()
                label = int(record["label"])
                if not 0 <= label <= 9:
                    raise ValueError(f"Invalid CIFAR-10 label {label} at row {rows}")
                name = f"image_{rows:05d}{image_extension(payload)}"
                (staging / name).write_bytes(payload)
                metadata.write(json.dumps({"file_name": name, "label": label, "text": ""}) + "\n")
                labels[label] += 1
                rows += 1
    if rows != 50000 or labels != Counter({i: 5000 for i in range(10)}):
        raise ValueError(f"Unexpected train rows/label counts: {rows}, {dict(sorted(labels.items()))}")

    manifest = {
        "dataset": REPO_ID,
        "revision": REVISION,
        "source_file": PARQUET_PATH,
        "source_file_size": local_parquet.stat().st_size,
        "source_hub_file_oid": EXPECTED_HUB_FILE_OID,
        "source_sha256": observed_sha256,
        "license": "unknown (as stated on the Hub dataset card)",
        "split": "train",
        "images": rows,
        "image_dimensions": [32, 32],
        "image_mode": "RGB",
        "label_counts": dict(sorted(labels.items())),
        "output_format": "Hugging Face imagefolder, preserving original encoded image bytes",
    }
    (staging / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(OUTPUT_DIR)
    print(json.dumps({"output": str(OUTPUT_DIR), **manifest}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
