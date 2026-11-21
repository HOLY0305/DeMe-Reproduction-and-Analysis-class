#!/usr/bin/env python3
"""Run exactly one frozen P17 training trajectory (A or B)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p17_common as c

import numpy as np
import torch
from diffusers import DDPMScheduler
from diffusers.optimization import get_scheduler


def optimizer_for(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=2e-5, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("A", "B"), required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    variant = args.variant
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "update_log.jsonl"
    events_path = run_dir / "input_events.jsonl"
    final_path = run_dir / "checkpoint-2000" / "diffusion_pytorch_model.bin"
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started_perf = time.perf_counter()
    status_path = run_dir / "status.txt"
    status_path.write_text(f"RUNNING variant={variant} started_utc={started_utc}\n", encoding="utf-8")
    command = (
        f"/raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/python -u "
        f"{Path(__file__).resolve()} --variant {variant} --run-dir {run_dir}\n"
    )
    (run_dir / "command.txt").write_text(command, encoding="utf-8")

    try:
        prereg = c.assert_preregistration_frozen()
        prereg_sha = c.sha256_file(c.PRE_REG)
        if prereg_sha != "e0dd3aec53662d430ee2a8c5cbdb4be9af5d40ddc461e26e0f9ce2b0d1bcb4d4":
            raise RuntimeError("Frozen preregistration hash changed")
        preflight = c.read_json(c.P17 / "runs/preflight/preflight_audit.json")
        if preflight.get("status") != "PASS" or preflight.get("formal_training_started") is not False:
            raise RuntimeError("Stage 0/1 P17 preflight is not PASS")
        input_manifest = c.read_json(c.INPUT_MANIFEST_PATH)
        if input_manifest["logical_microbatches_per_run"] != 8000 or input_manifest["examples_per_run"] != 128000:
            raise RuntimeError("Frozen P17 input stream has an unexpected length")
        if c.sha256_file(c.EVENT_HASH_PATH) != input_manifest["expected_event_hashes_file_sha256"]:
            raise RuntimeError("Frozen event hash list SHA changed")
        expected = c.read_json(c.EVENT_HASH_PATH)["event_sha256_by_microbatch"]
        if len(expected) != 8000:
            raise RuntimeError(f"Expected 8000 input event hashes; found {len(expected)}")
        if c.sha256_file(c.INDEX_STREAM_PATH) != input_manifest["image_index_stream_file_sha256"]:
            raise RuntimeError("Frozen image index stream SHA changed")
        index_stream = torch.from_numpy(np.load(c.INDEX_STREAM_PATH, allow_pickle=False).copy()).long()
        if index_stream.shape != (128000,):
            raise RuntimeError(f"Unexpected frozen index stream shape: {tuple(index_stream.shape)}")

        environment = c.check_environment()
        gpu_before = c.wait_for_gpu(4000)
        train_images = c.load_train_images()
        if tuple(train_images.shape) != (50000, 3, 32, 32) or train_images.dtype != torch.uint8:
            raise RuntimeError("CIFAR-10 train cache identity/shape failed")

        device = torch.device("cuda:0")
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        student = c.load_student_cpu()
        student.requires_grad_(True)
        initial_digest = c.state_digest(student)
        if initial_digest != preflight["student_initial_state_digest_A"] or initial_digest != preflight["student_initial_state_digest_B"]:
            raise RuntimeError("Training Student initial digest differs from frozen A/B preflight")
        if not all(parameter.requires_grad for parameter in student.parameters()):
            raise RuntimeError("Not all P11 Student parameters are trainable")
        student.train().to(device)

        teachers = None
        teacher_audits = []
        teacher_state_before = []
        if variant == "B":
            teachers = []
            for index in range(4):
                model, audit = c.load_teacher_cpu(index)
                model.eval().requires_grad_(False).to(device)
                teachers.append(model)
                teacher_audits.append(audit)
            teacher_state_before = [c.state_digest(model) for model in teachers]
            if any(model.training or any(p.requires_grad for p in model.parameters()) for model in teachers):
                raise RuntimeError("B Teacher is not fully frozen/eval")

        diffusion = DDPMScheduler(
            num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
            beta_schedule="linear", prediction_type="epsilon",
        )
        optimizer = optimizer_for(student)
        lr_scheduler = get_scheduler(
            "cosine", optimizer=optimizer, num_warmup_steps=100, num_training_steps=2000,
        )

        # Model/dropout RNG is reset independently from the CPU input generators.
        torch.manual_seed(20261118)
        torch.cuda.manual_seed_all(20261118)
        if variant == "B":
            for teacher in teachers:
                teacher.eval()

        c.write_json(run_dir / "run_config.json", {
            "protocol_id": prereg["protocol_id"], "variant": variant,
            "objective": "L_noise" if variant == "A" else "L_noise + 0.25 * L_KD",
            "preregistration_sha256": prereg_sha,
            "student_checkpoint_path": str(c.STUDENT_CKPT.resolve()),
            "student_checkpoint_sha256": c.sha256_file(c.STUDENT_CKPT),
            "student_initial_state_digest": initial_digest,
            "student_parameters": sum(p.numel() for p in student.parameters()),
            "student_trainable_parameters": sum(p.numel() for p in student.parameters() if p.requires_grad),
            "projection_count": len(student.adapter_list), "state_tensor_count": len(student.state_dict()),
            "teachers": teacher_audits,
            "optimizer": {"name": "AdamW", "lr": 2e-5, "betas": [0.95, 0.999], "eps": 1e-8, "weight_decay": 1e-6},
            "lr_scheduler": {"name": "cosine", "warmup_optimizer_updates": 100, "total_optimizer_updates": 2000},
            "train_seed": 20261118, "microbatch": 16, "gradient_accumulation": 4,
            "effective_batch": 64, "optimizer_updates": 2000, "input_microbatches": 8000,
            "input_stream_manifest_sha256": c.sha256_file(c.INPUT_MANIFEST_PATH),
            "precision": "FP32", "ema_shadow": False, "gradient_clipping": False,
            "noise_scheduler": "DDPMScheduler 1000 linear beta_start=0.0001 beta_end=0.02 epsilon",
            "prediction_type": "epsilon", "environment": environment,
            "authorized_gpu_before": gpu_before,
            "code_sha256": {path.name: c.sha256_file(path) for path in sorted(HERE.glob("*.py"))},
        })

        torch.cuda.reset_peak_memory_stats()
        stream_aggregate = hashlib.sha256()
        event_count = 0
        update_rows = []
        with log_path.open("w", encoding="utf-8", buffering=1) as log, events_path.open("w", encoding="utf-8", buffering=1) as event_log:
            for update in range(1, 2001):
                update_started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                noise_losses, kd_losses, total_losses = [], [], []
                route_counts = [0, 0, 0, 0]
                for micro in range(4):
                    k = (update - 1) * 4 + micro
                    indices, timesteps_cpu, epsilon_cpu, actual_hash = c.make_event_inputs(index_stream, k)
                    if actual_hash != expected[k]:
                        raise RuntimeError(f"Frozen input event mismatch at k={k}: {actual_hash} != {expected[k]}")
                    event_log.write(json.dumps({"microbatch_index": k, "sha256": actual_hash}, separators=(",", ":")) + "\n")
                    stream_aggregate.update(bytes.fromhex(actual_hash))
                    event_count += 1

                    x0 = c.prepare_clean_batch(train_images, indices).to(device, non_blocking=False)
                    timesteps = timesteps_cpu.to(device)
                    epsilon = epsilon_cpu.to(device)
                    x_t = diffusion.add_noise(x0, epsilon, timesteps)
                    noise_loss, kd_loss, total_loss, counts = c.loss_components(
                        student, teachers, x_t, timesteps, epsilon, lambda_kd=0.25 if variant == "B" else 0.0,
                    )
                    if not (torch.isfinite(noise_loss) and torch.isfinite(kd_loss) and torch.isfinite(total_loss)):
                        raise RuntimeError(f"Non-finite loss in {variant} at optimizer update {update}, microbatch {k}")
                    (total_loss / 4.0).backward()
                    noise_losses.append(float(noise_loss.detach().cpu()))
                    kd_losses.append(float(kd_loss.detach().cpu()))
                    total_losses.append(float(total_loss.detach().cpu()))
                    route_counts = [current + batch for current, batch in zip(route_counts, counts)]

                lr_used = float(optimizer.param_groups[0]["lr"])
                optimizer.step()
                lr_scheduler.step()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - update_started
                row = {
                    "update": update, "microbatches": 4, "lr_used": lr_used,
                    "noise_mse": float(np.mean(noise_losses)),
                    "kd_mse": float(np.mean(kd_losses)),
                    "loss": float(np.mean(total_losses)),
                    "route_counts": route_counts,
                    "input_event_indices": [(update - 1) * 4, update * 4 - 1],
                    "elapsed_seconds": elapsed,
                }
                log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                update_rows.append(row)
                if update % 100 == 0 or update == 1:
                    print(
                        f"{variant} update={update}/2000 loss={row['loss']:.7f} "
                        f"noise={row['noise_mse']:.7f} kd={row['kd_mse']:.7f} "
                        f"lr={lr_used:.9g} elapsed={elapsed:.2f}s "
                        f"gpu_peak_alloc={torch.cuda.max_memory_allocated()/1024**2:.0f}MiB",
                        flush=True,
                    )
        if event_count != 8000 or stream_aggregate.hexdigest() != input_manifest["expected_stream_sha256"]:
            raise RuntimeError("Actual 8,000 P17 input events did not match the frozen full-stream SHA")
        if len(update_rows) != 2000 or [row["update"] for row in update_rows] != list(range(1, 2001)):
            raise RuntimeError("Formal P17 run did not complete exactly 2,000 optimizer updates")

        teacher_state_after = [c.state_digest(model) for model in teachers] if teachers else []
        if teachers and teacher_state_before != teacher_state_after:
            raise RuntimeError("A frozen Teacher state changed during formal B training")
        if teachers and any(parameter.grad is not None for model in teachers for parameter in model.parameters()):
            raise RuntimeError("Teacher gradients were populated during formal B training")

        initial_model = c.load_student_cpu()
        initial_state = initial_model.state_dict()
        student_state = student.state_dict()
        squared_delta = 0.0
        squared_initial = 0.0
        family = {"backbone": {"changed_tensors": 0, "squared_delta": 0.0, "squared_initial": 0.0},
                  "projection": {"changed_tensors": 0, "squared_delta": 0.0, "squared_initial": 0.0}}
        for key, before in initial_state.items():
            after = student_state[key].detach().cpu()
            delta = after.float() - before.float()
            squared_delta += float(delta.square().sum())
            squared_initial += float(before.float().square().sum())
            family_name = "projection" if key.startswith("adapter_list.") else "backbone"
            family[family_name]["squared_delta"] += float(delta.square().sum())
            family[family_name]["squared_initial"] += float(before.float().square().sum())
            if not torch.equal(after, before):
                family[family_name]["changed_tensors"] += 1
        if family["backbone"]["changed_tensors"] == 0 or family["projection"]["changed_tensors"] == 0:
            raise RuntimeError("Formal P17 update did not change both U-Net backbone and Projection tensors")
        final_state_digest = c.state_digest(student)
        final_forward_input = torch.zeros((2, 3, 32, 32), device=device)
        final_forward_t = torch.tensor([0, 999], dtype=torch.long, device=device)
        student.eval()
        with torch.no_grad():
            final_forward = c.extract_epsilon(student(final_forward_input, final_forward_t))
        if tuple(final_forward.shape) != (2, 3, 32, 32) or not torch.isfinite(final_forward).all():
            raise RuntimeError("Final raw Student epsilon forward failed")
        final_forward_sha = hashlib.sha256(final_forward.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        final_path.parent.mkdir(parents=True, exist_ok=True)
        student.cpu()
        torch.save(student, final_path)
        checkpoint_sha = c.sha256_file(final_path)
        reloaded = torch.load(final_path, map_location="cpu")
        if c.state_digest(reloaded) != final_state_digest or len(reloaded.adapter_list) != 9:
            raise RuntimeError("Saved final raw Student cannot be reloaded with its exact state")
        checkpoint_record = c.file_record(final_path)

        elapsed_total = time.perf_counter() - started_perf
        summary = {
            "status": "COMPLETE", "variant": variant, "protocol_id": prereg["protocol_id"],
            "started_utc": started_utc, "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": elapsed_total, "optimizer_updates": 2000,
            "valid_optimizer_update_rows": len(update_rows), "effective_samples": event_count * 16,
            "input_microbatches": event_count, "input_event_stream_sha256": stream_aggregate.hexdigest(),
            "input_event_hashes_file_sha256": c.sha256_file(events_path),
            "all_input_events_match_frozen_manifest": True,
            "input_manifest_sha256": c.sha256_file(c.INPUT_MANIFEST_PATH),
            "student_initial_state_digest": initial_digest, "student_final_state_digest": final_state_digest,
            "parameter_delta_l2": float(np.sqrt(squared_delta)),
            "parameter_delta_relative_l2": float(np.sqrt(squared_delta / squared_initial)),
            "parameter_family_deltas": {
                key: {"changed_tensor_count": value["changed_tensors"],
                      "delta_l2": float(np.sqrt(value["squared_delta"])),
                      "relative_l2": float(np.sqrt(value["squared_delta"] / value["squared_initial"]))}
                for key, value in family.items()
            },
            "final_checkpoint": {**checkpoint_record, "model_state_digest": final_state_digest,
                                 "step": 2000, "raw_student_only": True,
                                 "forward_sha256": final_forward_sha, "forward_shape": [2, 3, 32, 32]},
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
            "authorized_gpu_before": gpu_before, "authorized_gpu_after": c.gpu_status(),
            "teacher_state_before": teacher_state_before, "teacher_state_after": teacher_state_after,
            "teacher_state_unchanged": teacher_state_before == teacher_state_after if teachers else None,
            "teacher_parameters_frozen": all(not p.requires_grad for model in teachers for p in model.parameters()) if teachers else None,
            "training_log_path": str(log_path), "training_log_sha256": c.sha256_file(log_path),
            "input_events_path": str(events_path), "run_config_path": str(run_dir / "run_config.json"),
            "code_sha256": {path.name: c.sha256_file(path) for path in sorted(HERE.glob("*.py"))},
        }
        c.write_json(run_dir / "training_summary.json", summary)
        status_path.write_text(
            f"COMPLETE variant={variant} updates=2000 checkpoint_sha256={checkpoint_sha} "
            f"input_stream_sha256={stream_aggregate.hexdigest()} completed_utc={summary['completed_utc']}\n",
            encoding="utf-8",
        )
        print(f"P17 {variant} COMPLETE updates=2000 checkpoint_sha256={checkpoint_sha}", flush=True)
        return 0
    except Exception as exc:
        failure = {"status": "FAIL", "variant": variant, "started_utc": started_utc,
                   "failed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "failure_type": type(exc).__name__, "failure_message": str(exc),
                   "authorized_gpu": c.gpu_status()}
        c.write_json(run_dir / "failure.json", failure)
        status_path.write_text(f"FAIL variant={variant} error={type(exc).__name__}:{exc}\n", encoding="utf-8")
        print(f"P17 {variant} FAIL: {type(exc).__name__}: {exc}", flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
