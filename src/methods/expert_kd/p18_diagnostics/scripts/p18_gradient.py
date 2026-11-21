#!/usr/bin/env python3
"""P17-input local gradient probe at initial P11 weights; no optimizer is created."""
from __future__ import annotations

import csv
import json
import math
import sys

import p18_common as p
import torch
from diffusers import DDPMScheduler


MICROBATCHES = [0, 1, 2, 3, 100, 101, 102, 103]
LAMBDA = 0.25


def gradient_summary(grad_noise, grad_kd, names):
    groups = {"all": [0, len(names)], "backbone": [], "projection": []}
    for index, name in enumerate(names):
        groups["projection" if "adapter_list." in name else "backbone"].append(index)
    result = {}
    for group, items in groups.items():
        if group == "all":
            indices = range(len(names))
        else:
            indices = items
        noise2 = kd2 = dot = 0.0
        noise_nonzero = 0
        kd_nonzero = 0
        for index in indices:
            gn, gk = grad_noise[index], grad_kd[index]
            if gn is None:
                continue
            if gk is None:
                gk = torch.zeros_like(gn)
            noise2 += float(gn.detach().double().square().sum())
            kd2 += float(gk.detach().double().square().sum())
            dot += float((gn.detach().double() * gk.detach().double()).sum())
            noise_nonzero += int(bool(torch.count_nonzero(gn).item()))
            kd_nonzero += int(bool(torch.count_nonzero(gk).item()))
        nrm, krm = math.sqrt(noise2), math.sqrt(kd2)
        result[group] = {
            "noise_grad_l2": nrm, "weighted_kd_grad_l2": krm,
            "weighted_kd_to_noise_grad_norm_ratio": krm / nrm if nrm else None,
            "gradient_cosine": dot / (nrm * krm) if nrm and krm else None,
            "nonzero_noise_parameter_tensors": noise_nonzero,
            "nonzero_weighted_kd_parameter_tensors": kd_nonzero,
        }
    return result


def main():
    gpu = p.authorized_gpu_status()
    rows = []
    status = "PASS"
    error = None
    if gpu["uuid"] != p.GPU_UUID or gpu["memory_free_mib"] < 4000 or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        status = "RESOURCE_SKIPPED"
        error = f"authorized GPU safety precondition not met: {gpu}"
        p.write_json(p.OUT / "evidence/logs/gradient_probe_status.json", {
            "status": status, "reason": error, "optimizer_steps": 0, "optimizer_created": False,
            "authorized_gpu": gpu,
        })
        write_csv(rows)
        print("gradient_probe_status=RESOURCE_SKIPPED")
        return

    student = None
    teachers = []
    state_before = None
    teacher_digests_before = []
    try:
        # Verify all exact P17 paired-input events before using their image/t/epsilon.
        index_stream = torch.from_numpy(__import__("numpy").load(p.P17 / "runs/preflight/image_index_stream.npy", allow_pickle=False).copy()).long()
        expected_rows = p.read_json(p.P17 / "runs/preflight/expected_input_event_sha256.json")["event_sha256_by_microbatch"]
        train_images = p.c.load_train_images()
        student = torch.load(p.STUDENT, map_location="cpu").to("cuda:0")
        student.requires_grad_(True).train()
        state_before = p.c.state_digest(student)
        names = [name for name, parameter in student.named_parameters() if parameter.requires_grad]
        params = [parameter for parameter in student.parameters() if parameter.requires_grad]
        if len(params) != len(names) or not params:
            raise RuntimeError("P11 baseline Student does not expose all trainable parameters")

        for index in range(4):
            teacher, audit = p.c.load_teacher_cpu(index)
            teacher.requires_grad_(False).eval().to("cuda:0")
            if not audit["all_parameters_frozen"] or teacher.training or any(q.requires_grad for q in teacher.parameters()):
                raise RuntimeError(f"P10 B{index} not frozen/eval in gradient probe")
            teacher_digests_before.append(p.c.state_digest(teacher))
            teachers.append(teacher)
        diffusion = DDPMScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                                  beta_schedule="linear", prediction_type="epsilon")
        torch.set_num_threads(4)

        for k in MICROBATCHES:
            indices, timesteps_cpu, epsilon_cpu, event_hash = p.c.make_event_inputs(index_stream, k)
            if event_hash != expected_rows[k]:
                raise RuntimeError(f"P17 input event hash mismatch at k={k}")
            clean = p.c.prepare_clean_batch(train_images, indices).to("cuda:0")
            timesteps = timesteps_cpu.to("cuda:0")
            epsilon = epsilon_cpu.to("cuda:0")
            noisy = diffusion.add_noise(clean, epsilon, timesteps)
            prediction = p.extract_epsilon(student(noisy, timesteps)).float()
            loss_noise = (prediction - epsilon).square().flatten(1).mean(1).mean()
            target, route_counts = p.c.teacher_target(teachers, noisy, timesteps)
            loss_kd = (prediction - target).square().flatten(1).mean(1).mean()
            weighted_kd = LAMBDA * loss_kd
            grad_noise = torch.autograd.grad(loss_noise, params, retain_graph=True, allow_unused=True)
            grad_kd = torch.autograd.grad(weighted_kd, params, retain_graph=False, allow_unused=True)
            grad_metrics = gradient_summary(grad_noise, grad_kd, names)
            rows.append({
                "status": "PASS", "microbatch_index": k, "input_event_sha256": event_hash,
                "image_indices_sha256": __import__("hashlib").sha256(indices.numpy().tobytes()).hexdigest(),
                "timestep_values": timesteps_cpu.tolist(), "routed_teacher_counts": route_counts,
                "noise_mse": float(loss_noise.detach().cpu()), "kd_mse": float(loss_kd.detach().cpu()),
                "weighted_kd_loss": float(weighted_kd.detach().cpu()),
                "weighted_kd_loss_to_noise_loss_ratio": float((weighted_kd / loss_noise).detach().cpu()),
                "all_gradients_finite": all(g is None or bool(torch.isfinite(g).all()) for g in list(grad_noise) + list(grad_kd)),
                **{f"{group}_{key}": value for group, metrics in grad_metrics.items() for key, value in metrics.items()},
            })
            print(f"gradient k={k} noise={rows[-1]['noise_mse']:.8f} weighted_kd_ratio={rows[-1]['all_weighted_kd_to_noise_grad_norm_ratio']:.6g} cosine={rows[-1]['all_gradient_cosine']:.6g}", flush=True)
            del grad_noise, grad_kd, prediction, target, clean, noisy, epsilon, timesteps
            torch.cuda.empty_cache()
            for parameter in params:
                if parameter.grad is not None:
                    raise RuntimeError("autograd.grad unexpectedly wrote into parameter.grad")

        state_after = p.c.state_digest(student)
        teacher_after = [p.c.state_digest(teacher) for teacher in teachers]
        if state_before != state_after:
            raise RuntimeError("P11 Student state changed during the read-only gradient probe")
        if teacher_digests_before != teacher_after:
            raise RuntimeError("A frozen P10 Teacher state changed during the gradient probe")
        if any(not row["all_gradients_finite"] for row in rows):
            raise RuntimeError("A non-finite gradient was observed")
        audit = {
            "status": status,
            "probe_checkpoint": "P11 initial Student",
            "checkpoint_sha256": p.sha256_file(p.STUDENT),
            "selected_microbatch_indices": MICROBATCHES,
            "actual_microbatches_completed": len(rows),
            "kd_lambda": LAMBDA,
            "teacher_checkpoint_sha256": p.P10_EXPERT_SHA,
            "student_state_unchanged": state_before == state_after,
            "teacher_states_unchanged": teacher_digests_before == teacher_after,
            "optimizer_created": False, "optimizer_step_calls": 0, "autograd_method": "torch.autograd.grad",
            "gradient_norm_interpretation": "local gradient scale and direction at P11 initialization on eight fixed P17 microbatches; not causal proof for final FID",
            "rows": rows,
            "gpu_before": gpu, "gpu_after": p.authorized_gpu_status(),
        }
    except torch.cuda.OutOfMemoryError as exc:
        status = "RESOURCE_SKIPPED"
        error = f"CUDA OOM during fixed-microbatch gradient probe: {exc}"
        audit = {"status": status, "reason": error, "actual_microbatches_completed": len(rows),
                 "selected_microbatch_indices": MICROBATCHES, "optimizer_created": False,
                 "optimizer_step_calls": 0, "rows": rows, "gpu_before": gpu,
                 "gpu_after": p.authorized_gpu_status()}
    except Exception as exc:
        status = "FAILED"
        error = f"{type(exc).__name__}: {exc}"
        audit = {"status": status, "reason": error, "actual_microbatches_completed": len(rows),
                 "selected_microbatch_indices": MICROBATCHES, "optimizer_created": False,
                 "optimizer_step_calls": 0, "rows": rows, "gpu_before": gpu,
                 "gpu_after": p.authorized_gpu_status()}
    finally:
        if student is not None:
            del student
        teachers.clear()
        torch.cuda.empty_cache()

    write_csv(rows)
    p.write_json(p.OUT / "evidence/logs/gradient_probe_status.json", audit)
    print(f"gradient_probe_status={audit['status']} completed={len(rows)}")


def write_csv(rows):
    path = p.OUT / "data/gradient_probe.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        fields = ["status", "microbatch_index", "input_event_sha256", "noise_mse", "kd_mse",
                  "weighted_kd_loss", "weighted_kd_loss_to_noise_loss_ratio"]
    else:
        fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
