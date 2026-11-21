#!/usr/bin/env python3
"""Verify formal A/B update counts, exact input pairing, and checkpoint identities."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p17_common as c


def read_lines(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    aroot = c.P17 / "runs/training/A_control"
    broot = c.P17 / "runs/training/B_expertKD"
    asum = c.read_json(aroot / "training_summary.json")
    bsum = c.read_json(broot / "training_summary.json")
    acfg = c.read_json(aroot / "run_config.json")
    bcfg = c.read_json(broot / "run_config.json")
    a_events = read_lines(aroot / "input_events.jsonl")
    b_events = read_lines(broot / "input_events.jsonl")
    expected = c.read_json(c.EVENT_HASH_PATH)["event_sha256_by_microbatch"]
    a_updates = read_lines(aroot / "update_log.jsonl")
    b_updates = read_lines(broot / "update_log.jsonl")

    if asum["status"] != "COMPLETE" or bsum["status"] != "COMPLETE":
        raise RuntimeError("Formal A/B training status is not COMPLETE")
    if asum["optimizer_updates"] != 2000 or bsum["optimizer_updates"] != 2000:
        raise RuntimeError("Formal P17 optimizer update count differs from 2,000")
    if len(a_updates) != 2000 or len(b_updates) != 2000:
        raise RuntimeError("Formal per-update log does not contain exactly 2,000 rows")
    if [row["update"] for row in a_updates] != list(range(1, 2001)) or [row["update"] for row in b_updates] != list(range(1, 2001)):
        raise RuntimeError("Formal training update indices have a gap or duplicate")
    if len(a_events) != 8000 or len(b_events) != 8000 or len(expected) != 8000:
        raise RuntimeError("P17 A/B input-event count must be exactly 8,000 per trajectory")
    a_sequence = [row["sha256"] for row in a_events]
    b_sequence = [row["sha256"] for row in b_events]
    if a_sequence != expected or b_sequence != expected or a_sequence != b_sequence:
        first = next((i for i, (x, y, z) in enumerate(zip(a_sequence, b_sequence, expected)) if x != y or y != z), None)
        raise RuntimeError(f"P17 A/B input event sequence mismatch; first differing microbatch={first}")
    aggregate = hashlib.sha256()
    for digest in a_sequence:
        aggregate.update(bytes.fromhex(digest))
    expected_aggregate = c.read_json(c.INPUT_MANIFEST_PATH)["expected_stream_sha256"]
    if aggregate.hexdigest() != expected_aggregate:
        raise RuntimeError("P17 A/B full input-stream aggregate SHA differs from frozen manifest")
    if asum["input_event_stream_sha256"] != expected_aggregate or bsum["input_event_stream_sha256"] != expected_aggregate:
        raise RuntimeError("Training summary input stream SHA mismatch")
    if asum["student_initial_state_digest"] != bsum["student_initial_state_digest"]:
        raise RuntimeError("A/B Student initial parameter digest differs")
    common_keys = (
        "student_checkpoint_sha256", "student_initial_state_digest", "optimizer", "lr_scheduler",
        "train_seed", "microbatch", "gradient_accumulation", "effective_batch",
        "optimizer_updates", "input_microbatches", "input_stream_manifest_sha256",
        "precision", "ema_shadow", "gradient_clipping", "noise_scheduler", "prediction_type",
    )
    mismatched_config = [key for key in common_keys if acfg.get(key) != bcfg.get(key)]
    if mismatched_config:
        raise RuntimeError(f"A/B shared training configuration mismatch: {mismatched_config}")
    if acfg["objective"] != "L_noise" or bcfg["objective"] != "L_noise + 0.25 * L_KD":
        raise RuntimeError("A/B objective difference does not match preregistration")
    for root, summary in ((aroot, asum), (broot, bsum)):
        checkpoint = Path(summary["final_checkpoint"]["path"])
        if c.sha256_file(checkpoint) != summary["final_checkpoint"]["sha256"]:
            raise RuntimeError(f"Final checkpoint SHA mismatch: {checkpoint}")
        if c.sha256_file(root / "update_log.jsonl") != summary["training_log_sha256"]:
            raise RuntimeError(f"Training log SHA mismatch: {root}")

    route_totals_b = [sum(row["route_counts"][i] for row in b_updates) for i in range(4)]
    if sum(route_totals_b) != 128000 or any(value <= 0 for value in route_totals_b):
        raise RuntimeError(f"B did not train with all four time bins: {route_totals_b}")
    if any(any(row["route_counts"]) for row in a_updates):
        raise RuntimeError("A control unexpectedly ran Teacher routes")

    audit = {
        "status": "PASS", "protocol_id": "P17_POSTMERGE_FOUR_EXPERT_KD_AB_V1",
        "A_updates": len(a_updates), "B_updates": len(b_updates),
        "A_microbatches": len(a_events), "B_microbatches": len(b_events),
        "A_effective_samples": asum["effective_samples"], "B_effective_samples": bsum["effective_samples"],
        "A_B_input_event_sequences_elementwise_equal": True,
        "A_event_sequence_sha256": hashlib.sha256("".join(a_sequence).encode("ascii")).hexdigest(),
        "B_event_sequence_sha256": hashlib.sha256("".join(b_sequence).encode("ascii")).hexdigest(),
        "training_input_stream_aggregate_sha256": aggregate.hexdigest(),
        "frozen_expected_input_stream_aggregate_sha256": expected_aggregate,
        "A_event_log_sha256": c.sha256_file(aroot / "input_events.jsonl"),
        "B_event_log_sha256": c.sha256_file(broot / "input_events.jsonl"),
        "shared_config_keys_equal": common_keys,
        "only_objective_difference": [acfg["objective"], bcfg["objective"]],
        "A_teacher_route_counts": [0, 0, 0, 0],
        "B_teacher_route_counts_total": route_totals_b,
        "A_initial_state_digest": asum["student_initial_state_digest"],
        "B_initial_state_digest": bsum["student_initial_state_digest"],
        "A_final_checkpoint_sha256": asum["final_checkpoint"]["sha256"],
        "B_final_checkpoint_sha256": bsum["final_checkpoint"]["sha256"],
        "A_final_state_digest": asum["student_final_state_digest"],
        "B_final_state_digest": bsum["student_final_state_digest"],
        "technical_recovery_or_formal_rerun": False,
    }
    c.write_json(c.P17 / "验收/data/paired_input_audit.json", audit)
    c.write_json(c.P17 / "验收/data/training_summary_A.json", asum)
    c.write_json(c.P17 / "验收/data/training_summary_B.json", bsum)
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
