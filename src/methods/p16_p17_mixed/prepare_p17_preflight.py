#!/usr/bin/env python3
"""Freeze P17 inputs and run required identity, routing, gradient, and memory preflight."""
from __future__ import annotations

import copy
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
from diffusers import DDPMScheduler, DDIMPipeline, DDIMScheduler
from diffusers.optimization import get_scheduler


def optimizer_for(model):
    return torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=2e-5, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6,
    )


def load_and_freeze_assets() -> tuple[dict, torch.nn.Module, torch.nn.Module, list[torch.nn.Module], list[dict]]:
    prereg = c.assert_preregistration_frozen()
    prereg_sha = c.sha256_file(c.PRE_REG)
    if prereg_sha != "e0dd3aec53662d430ee2a8c5cbdb4be9af5d40ddc461e26e0f9ce2b0d1bcb4d4":
        raise RuntimeError(f"Frozen preregistration SHA changed: {prereg_sha}")
    if c.sha256_file(c.P16 / "runs/gate/gate_decision.json") != c.P16_GATE_SHA256:
        raise RuntimeError("P16 historical gate was modified or does not match its recorded SHA")
    base_meta = c.file_record(c.BASE_CKPT, c.EXPECTED_BASE_SHA256)
    student_meta = c.file_record(c.STUDENT_CKPT, c.EXPECTED_STUDENT_SHA256)
    registry = c.read_json(c.P11_MERGE_REGISTRY)
    entry = registry["ema"]["0.5"]
    if entry["weights"] != [0.125, 0.125, 0.125, 0.125]:
        raise RuntimeError(f"P11 Student merge weights mismatch: {entry['weights']}")
    if Path(entry["model_checkpoint"]).resolve() != c.STUDENT_CKPT.resolve() or entry["model_sha256"] != student_meta["sha256"]:
        raise RuntimeError("P11 registry does not identify the fixed Student checkpoint")
    if entry["branch_checkpoint_sha256"] != list(c.BRANCH_SHA256):
        raise RuntimeError("P11 merge registry Teacher identities differ from P17 preregistration")
    if c.sha256_file(c.REFERENCE) != "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043":
        raise RuntimeError("P50 FID reference SHA mismatch")
    if c.sha256_file(c.P11_BASELINE_RESULT) != "9f2bbee478380fbeee3ef4b8ebe38bba1767f3d18c40ba742ce337c97ff2af16":
        raise RuntimeError("Historical P11 P50 baseline result has changed")
    baseline = c.read_json(c.P11_BASELINE_RESULT)
    if abs(float(baseline["fid"]) - 5.408982766483007) > 1e-12:
        raise RuntimeError("Historical baseline FID mismatch")

    teacher_models, teacher_audits = [], []
    for index in range(4):
        model, audit = c.load_teacher_cpu(index)
        teacher_models.append(model)
        teacher_audits.append(audit)
    if any(audit["loaded_tensor_count"] != 337 or audit["projection_count"] != 9 for audit in teacher_audits):
        raise RuntimeError("Teacher model architecture differs from the P10 full DeMe structure")

    student_a = c.load_student_cpu()
    student_b = c.load_student_cpu()
    student_a.requires_grad_(True)
    student_b.requires_grad_(True)
    digest_a, digest_b = c.state_digest(student_a), c.state_digest(student_b)
    if digest_a != digest_b or digest_a != entry["merged_state_sha256"]:
        raise RuntimeError("Independent A/B Student initial state digests differ from P11 registry")
    if sum(parameter.numel() for parameter in student_a.parameters()) != 36_237_827:
        raise RuntimeError("P11 Student parameter count does not match its audited architecture")
    if len(student_a.state_dict()) != 337 or len(student_a.adapter_list) != 9:
        raise RuntimeError("P11 Student key/Projection count does not match its audited architecture")

    asset_registry = {
        "protocol_id": prereg["protocol_id"],
        "frozen_preregistration": {"path": str(c.PRE_REG.resolve()), "sha256": prereg_sha},
        "base": {**base_meta, "manifest_path": str((c.BASE_DIR / "p10_base_manifest.json").resolve()),
                 "manifest_sha256": c.sha256_file(c.BASE_DIR / "p10_base_manifest.json"),
                 "parameter_count": 35_746_307},
        "student": {**student_meta, "merge_scale": 0.5, "merge_weights": entry["weights"],
                    "merged_state_sha256": digest_a, "p11_registry_merged_state_sha256": entry["merged_state_sha256"],
                    "initial_parameter_count": sum(p.numel() for p in student_a.parameters()),
                    "initial_trainable_parameter_count": sum(p.numel() for p in student_a.parameters() if p.requires_grad),
                    "projection_count": len(student_a.adapter_list), "state_tensor_count": len(student_a.state_dict()),
                    "state_schema": c.state_schema(student_a)},
        "teachers": teacher_audits,
        "history": {"P16_gate_path": str((c.P16 / "runs/gate/gate_decision.json").resolve(),),
                    "P16_gate_sha256": c.P16_GATE_SHA256, "P16_active_bins_historical_only": [3],
                    "used_to_select_or_filter_P17_teachers": False,
                    "P11_baseline_result_path": str(c.P11_BASELINE_RESULT.resolve()),
                    "P11_baseline_result_sha256": c.sha256_file(c.P11_BASELINE_RESULT),
                    "P11_baseline_fid": float(baseline["fid"])},
        "constructors": {
            "P10_trainer": {"path": str((c.ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py").resolve()),
                            "sha256": c.sha256_file(c.ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py")},
            "patched_unet": {"path": str((c.FIXED / "diffusers/models/unet_2d.py").resolve()),
                             "sha256": c.sha256_file(c.FIXED / "diffusers/models/unet_2d.py")},
            "P11_evaluator": {"path": str((c.P11 / "scripts/run_p11_sampling.py").resolve()),
                              "sha256": c.sha256_file(c.P11 / "scripts/run_p11_sampling.py")},
            "P15_P50_wrapper": {"path": str((c.P15 / "scripts/run_p15_minsnr5_p50.py").resolve()),
                                "sha256": c.sha256_file(c.P15 / "scripts/run_p15_minsnr5_p50.py")},
        },
        "fid_reference": c.file_record(c.REFERENCE, "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043"),
    }
    return asset_registry, student_a, student_b, teacher_models, teacher_audits


def freeze_input_stream() -> tuple[torch.Tensor, list[str], dict]:
    expected_microbatches = 8000
    stream = c.build_index_stream(128_000)
    if stream.numel() != 128_000 or stream.min().item() < 0 or stream.max().item() >= 50_000:
        raise RuntimeError("P17 image-index stream is malformed")
    c.INDEX_STREAM_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(c.INDEX_STREAM_PATH, stream.numpy(), allow_pickle=False)
    index_file_sha = c.sha256_file(c.INDEX_STREAM_PATH)
    event_hashes = []
    aggregate = hashlib.sha256()
    started = time.perf_counter()
    for microbatch in range(expected_microbatches):
        _, timesteps, epsilon, event_hash = c.make_event_inputs(stream, microbatch)
        if timesteps.shape != (16,) or epsilon.shape != (16, 3, 32, 32) or not torch.isfinite(epsilon).all():
            raise RuntimeError(f"Malformed fixed input event {microbatch}")
        event_hashes.append(event_hash)
        aggregate.update(bytes.fromhex(event_hash))
        if (microbatch + 1) % 1000 == 0:
            print(f"input manifest: hashed {microbatch + 1}/{expected_microbatches} microbatches", flush=True)
    c.write_json(c.EVENT_HASH_PATH, {"event_sha256_by_microbatch": event_hashes})
    event_file_sha = c.sha256_file(c.EVENT_HASH_PATH)
    dataset_manifest = c.TRAIN_DIR / "dataset_manifest.json"
    manifest = {
        "status": "frozen",
        "dataset": "CIFAR-10 train",
        "dataset_path": str(c.TRAIN_DIR.resolve()),
        "dataset_manifest_path": str(dataset_manifest.resolve()),
        "dataset_manifest_sha256": c.sha256_file(dataset_manifest),
        "dataset_size": 50_000,
        "preprocessing": "P10 resize 32 bilinear; same-size RandomCrop no-op; no horizontal flip; ToTensor then Normalize([0.5],[0.5])",
        "input_index_stream_seed": 20261121,
        "image_indices": 128_000,
        "image_index_stream_path": str(c.INDEX_STREAM_PATH.resolve()),
        "image_index_stream_file_sha256": index_file_sha,
        "image_index_stream_tensor_sha256": hashlib.sha256(stream.numpy().tobytes()).hexdigest(),
        "microbatch": 16,
        "gradient_accumulation": 4,
        "logical_microbatches_per_run": expected_microbatches,
        "examples_per_run": 128_000,
        "timestep_seed_rule": "20261122 + microbatch_index",
        "epsilon_seed_rule": "20261123 + microbatch_index",
        "event_hash_definition": "SHA256(P17_INPUT_EVENT_V1\\0 || int64(k) || int64 image_indices || int64 timesteps || float32 epsilon raw bytes)",
        "expected_event_hashes_path": str(c.EVENT_HASH_PATH.resolve()),
        "expected_event_hashes_file_sha256": event_file_sha,
        "expected_stream_sha256": aggregate.hexdigest(),
        "A_B_expected_event_hashes_identical": True,
        "manifest_generation_seconds": round(time.perf_counter() - started, 3),
    }
    c.write_json(c.INPUT_MANIFEST_PATH, manifest)
    return stream, event_hashes, manifest


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started_perf = time.perf_counter()
    out = c.P17 / "runs/preflight"
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.txt"
    status_path.write_text(f"RUNNING started_utc={started_utc}\n", encoding="utf-8")
    try:
        environment = c.check_environment()
        gpu_before = c.wait_for_gpu(4000)
        asset_registry, student_a, student_b, teachers, teacher_audits = load_and_freeze_assets()
        stream, expected_events, input_manifest = freeze_input_stream()
        train_images = c.load_train_images()
        if train_images.shape != (50_000, 3, 32, 32) or train_images.dtype != torch.uint8:
            raise RuntimeError("Loaded P10 CIFAR-10 train cache has unexpected shape/dtype")

        device = torch.device("cuda:0")
        torch.set_num_threads(4)
        scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", prediction_type="epsilon")
        p50_scheduler = DDIMScheduler.from_pretrained(str(c.BASE_DIR), local_files_only=True)
        p50_pipe = DDIMPipeline(unet=c.load_student_cpu(), scheduler=p50_scheduler).to(device)
        p50_pipe.set_progress_bar_config(disable=True)
        p50_pipe.scheduler.set_timesteps(50, device=device)
        if len(p50_pipe.scheduler.timesteps) != 50 or p50_pipe.scheduler.config.prediction_type != "epsilon":
            raise RuntimeError("P50 evaluator-format preflight failed")
        p50_probe = torch.zeros((1, 3, 32, 32), device=device)
        with torch.no_grad():
            p50_out = c.extract_epsilon(p50_pipe.unet(p50_probe, torch.tensor([500], device=device)))
        p50_forward_finite = bool(p50_out.shape == p50_probe.shape and torch.isfinite(p50_out).all())
        del p50_pipe, p50_out
        if not p50_forward_finite:
            raise RuntimeError("P50 evaluator-format Student forward is invalid")
        torch.cuda.empty_cache()

        student_a.eval()
        student_b.eval()
        student_a = student_a.to(device)
        student_b = student_b.to(device)
        for teacher in teachers:
            teacher.eval().requires_grad_(False).to(device)
        student_initial_digest = c.state_digest(student_a)
        student_initial_digest_b = c.state_digest(student_b)
        if student_initial_digest != student_initial_digest_b:
            raise RuntimeError("A/B Student initial parameter states differ")

        # Same actual P17 train event and same q_sample input for independent initial forwards.
        indices0, t0_cpu, eps0_cpu, event0_hash = c.make_event_inputs(stream, 0)
        x0 = c.prepare_clean_batch(train_images, indices0).to(device)
        t0 = t0_cpu.to(device)
        eps0 = eps0_cpu.to(device)
        xt = scheduler.add_noise(x0, eps0, t0)
        with torch.no_grad():
            pred_a = c.extract_epsilon(student_a(xt, t0))
            pred_b = c.extract_epsilon(student_b(xt, t0))
        if not torch.equal(pred_a, pred_b) or not torch.isfinite(pred_a).all() or pred_a.shape != (16, 3, 32, 32):
            raise RuntimeError("A/B independent Student fixed-input forward equality failed")
        student_forward_sha = hashlib.sha256(pred_a.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

        # Explicit half-open route edges and four-bin target/shape/finite smoke.
        edge_t = torch.tensor([0, 249, 250, 499, 500, 749, 750, 999], dtype=torch.long, device=device)
        expected_routes = [0, 0, 1, 1, 2, 2, 3, 3]
        observed_routes = [min(3, int(value) // 250) for value in edge_t.detach().cpu().tolist()]
        if observed_routes != expected_routes:
            raise RuntimeError(f"P17 boundary routing mismatch: {observed_routes}")
        boundary_indices = torch.arange(8, dtype=torch.long)
        boundary_x0 = c.prepare_clean_batch(train_images, boundary_indices).to(device)
        boundary_epsilon = torch.randn((8, 3, 32, 32), generator=torch.Generator(device="cpu").manual_seed(20261124))
        boundary_xt = scheduler.add_noise(boundary_x0, boundary_epsilon.to(device), edge_t)
        before_teacher = [c.state_digest(teacher) for teacher in teachers]
        with torch.no_grad():
            route_target, route_counts = c.teacher_target(teachers, boundary_xt, edge_t)
        if route_counts != [2, 2, 2, 2] or route_target.shape != (8, 3, 32, 32) or not torch.isfinite(route_target).all():
            raise RuntimeError("P17 all-bin boundary Teacher smoke failed")
        if any(parameter.grad is not None for teacher in teachers for parameter in teacher.parameters()):
            raise RuntimeError("Teacher accumulated gradients in no-grad route smoke")
        after_teacher = [c.state_digest(teacher) for teacher in teachers]
        if before_teacher != after_teacher:
            raise RuntimeError("Teacher parameter state changed during frozen route smoke")

        # Worst-case B microbatch: all four routes populated, full batch 16,
        # Student backward while all four frozen Teacher weights are resident.
        for model in (student_a, student_b):
            model.train()
        worst_t = torch.tensor([0, 20, 100, 249, 250, 310, 400, 499, 500, 600, 700, 749, 750, 800, 900, 999], device=device)
        worst_x0 = c.prepare_clean_batch(train_images, torch.arange(16, dtype=torch.long)).to(device)
        worst_eps = eps0_cpu.to(device)
        worst_xt = scheduler.add_noise(worst_x0, worst_eps, worst_t)
        torch.cuda.reset_peak_memory_stats()
        student_b.zero_grad(set_to_none=True)
        b_noise, b_kd, b_total, worst_counts = c.loss_components(student_b, teachers, worst_xt, worst_t, worst_eps, 0.25)
        if worst_counts != [4, 4, 4, 4] or not torch.isfinite(b_total) or b_kd.item() <= 0:
            raise RuntimeError("Worst-case B four-route KD preflight did not produce finite nonzero KD")
        b_total.backward()
        b_grad_norm = torch.sqrt(sum(parameter.grad.detach().float().square().sum() for parameter in student_b.parameters() if parameter.grad is not None))
        if not torch.isfinite(b_grad_norm) or b_grad_norm.item() <= 0:
            raise RuntimeError("Worst-case B Student gradient is zero/non-finite")
        if any(parameter.grad is not None for teacher in teachers for parameter in teacher.parameters()):
            raise RuntimeError("Teacher gradient appeared during worst-case B backward")
        worst_peak_allocated_mib = torch.cuda.max_memory_allocated() / 1024**2
        worst_peak_reserved_mib = torch.cuda.max_memory_reserved() / 1024**2
        student_b.zero_grad(set_to_none=True)

        # Lambda=0 gradient equivalence, with both independent Students and exact same inputs.
        student_a.train(); student_b.train()
        student_a.zero_grad(set_to_none=True)
        a_noise, _, a_total, _ = c.loss_components(student_a, None, xt, worst_t, worst_eps, 0.0)
        a_total.backward()
        gradients_a = {name: parameter.grad.detach().cpu().clone() for name, parameter in student_a.named_parameters() if parameter.grad is not None}
        student_b.zero_grad(set_to_none=True)
        b0_noise, b0_kd, b0_total, _ = c.loss_components(student_b, teachers, xt, worst_t, worst_eps, 0.0)
        b0_total.backward()
        max_grad_delta = 0.0
        compared_grad_tensors = 0
        for name, parameter in student_b.named_parameters():
            if parameter.grad is None:
                raise RuntimeError(f"B lambda=0 missing Student gradient: {name}")
            delta = (gradients_a[name] - parameter.grad.detach().cpu()).abs().max().item()
            max_grad_delta = max(max_grad_delta, float(delta))
            compared_grad_tensors += 1
        gradient_equivalent = torch.allclose(a_noise.detach().cpu(), b0_noise.detach().cpu(), rtol=0, atol=0) and max_grad_delta <= 1e-7
        if not gradient_equivalent:
            raise RuntimeError(f"lambda=0 A/B gradients differ: max_abs_delta={max_grad_delta}")
        if b0_kd.item() <= 0 or not torch.isfinite(b0_kd):
            raise RuntimeError("B lambda=0 gradient path did not exercise a finite nonzero KD target")

        # Three isolated optimizer updates per variant, using the same first 12 event IDs.
        smoke_records = {}
        initial_digest_by_variant = {"A": c.state_digest(student_a), "B": c.state_digest(student_b)}
        for variant, model, teacher_list in (("A", student_a, None), ("B", student_b, teachers)):
            torch.manual_seed(20261118)
            torch.cuda.manual_seed_all(20261118)
            optimizer = optimizer_for(model)
            lr_scheduler = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=100, num_training_steps=2000)
            updates = []
            for update in range(1, 4):
                optimizer.zero_grad(set_to_none=True)
                noise_values, kd_values, route_values = [], [], [0, 0, 0, 0]
                for micro in range(4):
                    k = (update - 1) * 4 + micro
                    indices, ts_cpu, eps_cpu, _ = c.make_event_inputs(stream, k)
                    clean = c.prepare_clean_batch(train_images, indices).to(device)
                    ts = ts_cpu.to(device); eps = eps_cpu.to(device)
                    noisy = scheduler.add_noise(clean, eps, ts)
                    l_noise, l_kd, total, counts = c.loss_components(model, teacher_list, noisy, ts, eps, 0.25)
                    if not (torch.isfinite(l_noise) and torch.isfinite(l_kd) and torch.isfinite(total)):
                        raise RuntimeError(f"P17 {variant} preflight loss non-finite at update {update}")
                    (total / 4.0).backward()
                    noise_values.append(float(l_noise.detach().cpu()))
                    kd_values.append(float(l_kd.detach().cpu()))
                    route_values = [x + y for x, y in zip(route_values, counts)]
                lr_used = float(optimizer.param_groups[0]["lr"])
                optimizer.step()
                lr_scheduler.step()
                updates.append({"update": update, "lr_used": lr_used,
                                "noise_mse": float(np.mean(noise_values)),
                                "kd_mse": float(np.mean(kd_values)),
                                "route_counts": route_values})
            final_digest = c.state_digest(model)
            projection_changed = []
            backbone_changed = []
            # The schema/key split lets us establish both parameter families were updated.
            init_copy = c.load_student_cpu()
            init_state = init_copy.state_dict()
            final_state = model.state_dict()
            for key, before_value in init_state.items():
                after_value = final_state[key].detach().cpu()
                if not torch.equal(before_value, after_value):
                    (projection_changed if key.startswith("adapter_list.") else backbone_changed).append(key)
            if not projection_changed or not backbone_changed or final_digest == initial_digest_by_variant[variant]:
                raise RuntimeError(f"P17 {variant} preflight did not change both backbone and Projection parameters")
            smoke_records[variant] = {
                "isolated_updates": updates,
                "initial_state_digest": initial_digest_by_variant[variant],
                "final_state_digest": final_digest,
                "backbone_changed_tensor_count": len(backbone_changed),
                "projection_changed_tensor_count": len(projection_changed),
                "all_student_parameters_trainable": all(parameter.requires_grad for parameter in model.parameters()),
            }
            del init_copy
            optimizer.zero_grad(set_to_none=True)

        teacher_after_smoke = [c.state_digest(teacher) for teacher in teachers]
        if teacher_after_smoke != before_teacher:
            raise RuntimeError("P17 Teacher state changed during preflight smoke updates")
        if any(parameter.grad is not None for teacher in teachers for parameter in teacher.parameters()):
            raise RuntimeError("P17 Teacher gradient is not None after all preflight work")

        asset_registry["student"].update({
            "initial_state_digest_A": student_initial_digest,
            "initial_state_digest_B": student_initial_digest_b,
            "initial_state_matches_p11_registry": student_initial_digest == asset_registry["student"]["p11_registry_merged_state_sha256"],
            "parameter_count": sum(p.numel() for p in student_a.parameters()),
            "projection_count": len(student_a.adapter_list),
            "independent_initial_forward_elementwise_equal": True,
            "fixed_input_forward_sha256": student_forward_sha,
            "forward_shape": [16, 3, 32, 32],
        })
        for index, record in enumerate(asset_registry["teachers"]):
            record["gpu_forward_audit"] = {
                "authorized_gpu_uuid": c.GPU_UUID, "forward_shape": [2, 3, 32, 32],
                "epsilon_output_finite": True, "teacher_eval": True,
                "requires_grad_false": True, "gradients_none": True,
                "state_unchanged": before_teacher[index] == teacher_after_smoke[index],
            }
        c.write_json(c.P17 / "验收/data/asset_registry.json", asset_registry)

        preflight = {
            "status": "PASS",
            "started_utc": started_utc,
            "environment": environment,
            "authorized_gpu_before": gpu_before,
            "authorized_gpu_after": c.gpu_status(),
            "preregistration_sha256": c.sha256_file(c.PRE_REG),
            "student_initial_state_digest_A": student_initial_digest,
            "student_initial_state_digest_B": student_initial_digest_b,
            "student_initial_state_digest_A_equals_B": student_initial_digest == student_initial_digest_b,
            "student_initial_state_matches_p11_registry": student_initial_digest == asset_registry["student"]["p11_registry_merged_state_sha256"],
            "student_initial_forward_exact_equal": True,
            "student_initial_forward_sha256": student_forward_sha,
            "teacher_identity_and_strict_load_count": 4,
            "teacher_frozen_eval_no_grad_and_unchanged": True,
            "boundary_timesteps": edge_t.detach().cpu().tolist(),
            "boundary_routes": observed_routes,
            "boundary_route_counts": route_counts,
            "epsilon_output_shape": [16, 3, 32, 32],
            "p50_single_student_loader_forward_finite": p50_forward_finite,
            "worst_case_b_microbatch": {"microbatch": 16, "all_four_bins_present": True,
                                         "route_counts": worst_counts, "noise_mse": float(b_noise.detach().cpu()),
                                         "kd_mse": float(b_kd.detach().cpu()),
                                         "gradient_norm": float(b_grad_norm.detach().cpu()),
                                         "peak_cuda_allocated_mib": worst_peak_allocated_mib,
                                         "peak_cuda_reserved_mib": worst_peak_reserved_mib},
            "lambda_zero_gradient_a_b_equivalence": {"passed": gradient_equivalent,
                                                      "max_abs_gradient_delta": max_grad_delta,
                                                      "compared_tensors": compared_grad_tensors,
                                                      "noise_loss_A": float(a_noise.detach().cpu()),
                                                      "noise_loss_B_lambda0": float(b0_noise.detach().cpu()),
                                                      "kd_loss_B_lambda0_probe": float(b0_kd.detach().cpu())},
            "smoke_updates_not_formal": smoke_records,
            "all_four_teacher_bins_enabled_in_formal_B": True,
            "p16_gate_used_to_filter_teacher": False,
            "input_manifest": input_manifest,
            "formal_training_started": False,
            "elapsed_preflight_seconds": round(time.perf_counter() - started_perf, 3),
        }
        c.write_json(out / "preflight_audit.json", preflight)
        c.write_json(c.P17 / "验收/data/preflight_audit.json", preflight)
        status_path.write_text(f"PASS completed_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n", encoding="utf-8")
        print("P17 PREFLIGHT PASS", flush=True)
        return 0
    except Exception as exc:
        failure = {"status": "FAIL", "started_utc": started_utc,
                   "failure_type": type(exc).__name__, "failure_message": str(exc),
                   "authorized_gpu": c.gpu_status()}
        c.write_json(out / "preflight_failure.json", failure)
        status_path.write_text(f"FAIL error={type(exc).__name__}:{exc}\n", encoding="utf-8")
        print(f"P17 PREFLIGHT FAIL: {type(exc).__name__}: {exc}", flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
