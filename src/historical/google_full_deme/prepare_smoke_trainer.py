#!/usr/bin/env python3
"""Create a logged, one-run derivative without changing fixed DeMe sources."""

import argparse
import difflib
import hashlib
import json
from pathlib import Path


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected one occurrence for {label}, found {count}")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    original = args.source.read_text(encoding="utf-8")
    derived = original
    derived = replace_once(derived, "import inspect\n", "import inspect\nimport json\n", "json logging import")
    derived = replace_once(
        derived,
        'choices=["tensorboard", "wandb"],',
        'choices=["tensorboard", "wandb", "none"],',
        "no-tracker CLI option",
    )
    derived = replace_once(
        derived,
        "        log_with=args.logger,",
        '        log_with=None if args.logger == "none" else args.logger,',
        "no-tracker Accelerator setup",
    )
    derived = replace_once(
        derived,
        "        accelerator.init_trackers(run)",
        '        if args.logger != "none":\n            accelerator.init_trackers(run)',
        "skip absent external tracker initialization",
    )
    derived = replace_once(
        derived,
        "    if args.use_ema:\n        ema_model.to(accelerator.device)\n",
        "    if args.use_ema:\n        ema_model.to(accelerator.device)\n\n"
        "    if torch.cuda.is_available():\n        torch.cuda.reset_peak_memory_stats()\n",
        "reset GPU peak memory counter before updates",
    )
    derived = replace_once(
        derived,
        "            accelerator.log(logs, step=global_step)",
        '            logger.info("STEP_METRICS %s", json.dumps({**logs, "total_loss": logs["loss"] + logs["kd_loss"]}, sort_keys=True))',
        "write per-update loss metrics to the run log",
    )
    derived = replace_once(
        derived,
        "    accelerator.end_training()",
        "    if torch.cuda.is_available():\n"
        "        logger.info(\n"
        '            "CUDA_PEAK_MEMORY allocated_bytes=%d reserved_bytes=%d",\n'
        "            torch.cuda.max_memory_allocated(),\n"
        "            torch.cuda.max_memory_reserved(),\n"
        "        )\n"
        "    accelerator.end_training()",
        "record peak CUDA memory at training end",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(derived, encoding="utf-8")
    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            derived.splitlines(keepends=True),
            fromfile=str(args.source),
            tofile=str(args.output),
        )
    )
    args.output.with_suffix(".diff").write_text(diff, encoding="utf-8")
    manifest = {
        "source": str(args.source.resolve()),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "derived": str(args.output.resolve()),
        "derived_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "overlay_sha256": sha256(diff),
        "overlay_purpose": [
            "disable unavailable external experiment tracker",
            "log per-update scalar metrics to the captured process log",
            "record peak CUDA allocated and reserved memory",
        ],
    }
    args.output.with_name("runtime_overlay_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
