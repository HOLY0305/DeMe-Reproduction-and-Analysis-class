#!/usr/bin/env python3
"""Stage-0 identity, training-artifact and P50 record audit; writes only to P18."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import p18_common as p
import torch


def schema(model):
    return [
        {"key": k, "shape": list(v.shape), "dtype": str(v.dtype)}
        for k, v in sorted(model.state_dict().items())
    ]


def safe_finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor.detach()).all().item())


def run_identity() -> dict:
    prereg = p.read_json(p.OUT / "protocol/P18_PREREGISTRATION.json")
    p10_base = p.file_record(p.BASE / "diffusion_pytorch_model.bin", p.EXPECTED_BASE_SHA)
    models = {}
    schemas = {}
    identity_issues = []
    p.require_authorized_gpu(4000)

    for name, path in p.MODEL_PATHS.items():
        expected = p.EXPECTED_MODEL_SHA[name]
        checkpoint = p.file_record(path, expected)
        if not checkpoint["matches_expected"]:
            identity_issues.append(f"{name} checkpoint SHA mismatch")
            models[name] = {"checkpoint": checkpoint, "status": "SHA_MISMATCH"}
            continue
        model = torch.load(path, map_location="cpu")
        if not isinstance(model, torch.nn.Module):
            identity_issues.append(f"{name} serialized object is not a torch.nn.Module")
            models[name] = {"checkpoint": checkpoint, "status": "NOT_MODULE"}
            continue
        model.eval()
        tensor_schema = schema(model)
        schemas[name] = tensor_schema
        projection_count = len(getattr(model, "adapter_list", []) or [])
        tensor_count = len(tensor_schema)
        param_count = sum(v.numel() for v in model.parameters())
        dtype_counts = {}
        finite = True
        for key, value in model.state_dict().items():
            dtype_counts[str(value.dtype)] = dtype_counts.get(str(value.dtype), 0) + 1
            finite = finite and safe_finite(value)
        state_before = p.c.state_digest(model)
        if tensor_count != 337 or projection_count != 9 or param_count != 36_237_827:
            identity_issues.append(f"{name} architecture counts differ from P17 contract")
        if not finite:
            identity_issues.append(f"{name} contains non-finite state values")

        model = model.to("cuda:0")
        device = torch.device("cuda:0")
        fixed_gen = torch.Generator(device="cpu").manual_seed(2026111904)
        fixed_x = torch.randn((4, 3, 32, 32), generator=fixed_gen, dtype=torch.float32).to(device)
        fixed_t = torch.tensor([0, 249, 500, 999], dtype=torch.long, device=device)
        x_hash = hashlib.sha256(fixed_x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        torch.cuda.synchronize()
        with torch.no_grad():
            model.eval()
            eval_prediction = p.extract_epsilon(model(fixed_x, fixed_t)).float()
            eval_finite = safe_finite(eval_prediction)
            eval_shape = list(eval_prediction.shape)
            eval_rms = float(eval_prediction.square().mean().sqrt().cpu())
            eval_sha = hashlib.sha256(eval_prediction.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            torch.manual_seed(2026111905)
            torch.cuda.manual_seed_all(2026111905)
            model.train()
            train_prediction = p.extract_epsilon(model(fixed_x, fixed_t)).float()
            train_finite = safe_finite(train_prediction)
            mode_delta = train_prediction - eval_prediction
            mode_rmse = float(mode_delta.square().mean().sqrt().cpu())
            mode_max_abs = float(mode_delta.abs().max().cpu())
        torch.cuda.synchronize()
        model.eval()
        state_after_mode_probe = p.c.state_digest(model)
        models[name] = {
            "checkpoint": checkpoint,
            "status": "PASS",
            "state_values_sha256": state_before,
            "state_values_sha256_after_mode_probe": state_after_mode_probe,
            "mode_probe_mutated_state_in_memory": state_before != state_after_mode_probe,
            "state_schema_sha256": p.sha256_json(tensor_schema),
            "state_tensor_count": tensor_count,
            "parameter_count": param_count,
            "projection_count": projection_count,
            "state_dtype_counts": dtype_counts,
            "all_state_finite": finite,
            "device_forward": {
                "device": "cuda:0 / Tesla V100-SXM2-32GB",
                "input_sha256": x_hash,
                "eval_output_shape": eval_shape,
                "eval_output_finite": eval_finite,
                "train_output_finite": train_finite,
                "eval_output_rms": eval_rms,
                "eval_output_sha256": eval_sha,
                "eval_vs_train_rmse": mode_rmse,
                "eval_vs_train_max_abs": mode_max_abs,
                "mode_outputs_bitwise_equal": mode_max_abs == 0.0,
            },
        }
        if eval_shape != [4, 3, 32, 32] or not eval_finite or not train_finite:
            identity_issues.append(f"{name} forward probe failed")
        if state_before != state_after_mode_probe:
            identity_issues.append(f"{name} state changed during in-memory mode probe")
        del fixed_x, fixed_t, eval_prediction, train_prediction, model
        torch.cuda.empty_cache()

    common_schema = schemas.get("P11")
    for name in ("A", "B"):
        if common_schema is None or schemas.get(name) != common_schema:
            identity_issues.append(f"{name} key/shape/dtype schema differs from P11")

    teachers = []
    for index, expected_sha in enumerate(p.P10_EXPERT_SHA):
        branch = p.P10_RUN / f"branch_{index:02d}"
        checkpoint_path = branch / "output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        try:
            model, audit = p.c.load_teacher_cpu(index)
            audit["strict_load_identity"] = "PASS"
            audit["file_sha256_matches_preregistration"] = audit["checkpoint"]["sha256"] == expected_sha
            audit["state_finite"] = all(safe_finite(v) for v in model.state_dict().values())
            if audit["loaded_tensor_count"] != 337 or audit["projection_count"] != 9 or not audit["all_parameters_frozen"] or not audit["eval"] or not audit["state_finite"]:
                identity_issues.append(f"P10 B{index} strict identity/frozen-state audit failed")
            teachers.append(audit)
            del model
        except Exception as exc:
            identity_issues.append(f"P10 B{index} failed strict local load: {type(exc).__name__}: {exc}")
            teachers.append({"branch": f"B{index}", "checkpoint": str(checkpoint_path), "status": "LOAD_FAILED", "error": f"{type(exc).__name__}: {exc}"})

    # P17's stored training records, event hashes, raw Student endpoint and FID metadata.
    p11_result = p.read_json(p.P11_RESULT)
    p11_noise_path = Path(p11_result["noise_hashes"])
    p11_noise = p.read_json(p11_noise_path)["noise_sha256_by_batch"]
    p17_training = {}
    event_lists = {}
    p17_fid_records = {}
    noise_bank_match = {}
    for variant in ("A", "B"):
        run_dir = p.P17_TRAIN[variant]
        config = p.read_json(run_dir / "run_config.json")
        summary = p.read_json(run_dir / "training_summary.json")
        log_path = run_dir / "update_log.jsonl"
        log_rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        updates = [row.get("update") for row in log_rows]
        log_finite = all(
            all(math.isfinite(float(row[k])) for k in ("lr_used", "noise_mse", "kd_mse", "loss"))
            for row in log_rows
        )
        if updates != list(range(1, 2001)) or not log_finite:
            identity_issues.append(f"P17 {variant} update log is incomplete, duplicated, or non-finite")
        if summary.get("status") != "COMPLETE" or summary.get("optimizer_updates") != 2000 or not summary.get("final_checkpoint", {}).get("raw_student_only"):
            identity_issues.append(f"P17 {variant} endpoint is not the recorded raw Student at update 2000")
        if summary.get("final_checkpoint", {}).get("sha256") != p.EXPECTED_MODEL_SHA[variant]:
            identity_issues.append(f"P17 {variant} summary checkpoint SHA differs from preregistration")
        if summary.get("final_checkpoint", {}).get("model_state_digest") != models.get(variant, {}).get("state_values_sha256"):
            identity_issues.append(f"P17 {variant} recomputed state digest differs from training summary")
        if config.get("ema_shadow") is not False or config.get("gradient_clipping") is not False:
            identity_issues.append(f"P17 {variant} run_config disagrees with source endpoint assumptions")
        events_path = run_dir / "input_events.jsonl"
        event_rows = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        hashes = [row["sha256"] for row in event_rows]
        event_aggregate = hashlib.sha256(b"".join(bytes.fromhex(d) for d in hashes)).hexdigest()
        if len(hashes) != 8000 or event_aggregate != p.EXPECTED_EVENT_AGGREGATE:
            identity_issues.append(f"P17 {variant} paired event aggregate differs from preregistration")
        event_lists[variant] = hashes
        p17_training[variant] = {
            "run_config_path": str((run_dir / "run_config.json").resolve()),
            "run_config_sha256": p.sha256_file(run_dir / "run_config.json"),
            "training_summary_path": str((run_dir / "training_summary.json").resolve()),
            "training_summary_sha256": p.sha256_file(run_dir / "training_summary.json"),
            "update_log_path": str(log_path.resolve()), "update_log_sha256": p.sha256_file(log_path),
            "update_rows": len(log_rows), "updates_contiguous_1_to_2000": updates == list(range(1, 2001)),
            "all_logged_losses_and_lr_finite": log_finite,
            "gradient_norm_recorded": any("gradient_norm" in row for row in log_rows),
            "input_events_path": str(events_path.resolve()), "input_events_file_sha256": p.sha256_file(events_path),
            "input_event_count": len(hashes), "input_event_aggregate_sha256": event_aggregate,
            "final_checkpoint_raw_student_only": summary.get("final_checkpoint", {}).get("raw_student_only"),
            "ema_shadow": config.get("ema_shadow"), "gradient_clipping": config.get("gradient_clipping"),
            "initial_state_digest": config.get("student_initial_state_digest"),
            "final_checkpoint_sha256": summary.get("final_checkpoint", {}).get("sha256"),
            "final_state_values_sha256": summary.get("final_checkpoint", {}).get("model_state_digest"),
            "objective": config.get("objective"),
            "optimizer": config.get("optimizer"), "lr_scheduler": config.get("lr_scheduler"),
            "training_summary": summary,
        }
        fid_path = p.P17_FID[variant]
        fid = p.read_json(fid_path)
        noise_path = Path(fid["noise_hashes"])
        noise = p.read_json(noise_path)["noise_sha256_by_batch"]
        matches = len(noise) == len(p11_noise) == 3125 and all(noise.get(k) == v for k, v in p11_noise.items())
        noise_bank_match[variant] = matches
        p17_fid_records[variant] = {
            "result_path": str(fid_path.resolve()), "result_sha256": p.sha256_file(fid_path),
            "status": fid.get("status"), "fid": fid.get("fid"), "samples": fid.get("samples"),
            "protocol": fid.get("protocol"), "seed": fid.get("seed"), "model_sha256": fid.get("model_sha256"),
            "scheduler_config": fid.get("scheduler_config"), "scheduler_config_sha256": fid.get("scheduler_config_sha256"),
            "scheduler_settings": fid.get("scheduler_settings"), "timesteps": fid.get("timesteps"), "eta": fid.get("eta"),
            "fid_reference": fid.get("fid_reference"), "fid_reference_sha256": fid.get("fid_reference_sha256"),
            "noise_hashes_path": str(noise_path.resolve()), "noise_hashes_file_sha256": p.sha256_file(noise_path),
            "noise_hash_count": len(noise), "exact_match_to_P11_noise_bank": matches,
        }
        if fid.get("status") != "completed" or fid.get("samples") != 50000 or fid.get("protocol") != "P50" or not matches:
            identity_issues.append(f"P17 {variant} FID record/P50 pairing audit failed")
        if fid.get("model_sha256") != p.EXPECTED_MODEL_SHA[variant]:
            identity_issues.append(f"P17 {variant} FID JSON model identity mismatch")
        if (fid.get("scheduler_config_sha256") != p11_result.get("scheduler_config_sha256")
                or fid.get("fid_reference_sha256") != p11_result.get("fid_reference_sha256")
                or fid.get("timesteps") != p11_result.get("timesteps")
                or fid.get("eta") != p11_result.get("eta")):
            identity_issues.append(f"P17 {variant} sampler/reference differs from historical P11 metadata")

    if event_lists.get("A") != event_lists.get("B"):
        identity_issues.append("P17 A/B event lists are not identical")
    if p17_training.get("A", {}).get("initial_state_digest") != p17_training.get("B", {}).get("initial_state_digest"):
        identity_issues.append("P17 A/B did not record the same Student initialization digest")
    if p11_result.get("model_sha256") != p.EXPECTED_MODEL_SHA["P11"] or p11_result.get("fid_reference_sha256") != "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043":
        identity_issues.append("P11 official P50 identity/reference mismatch")
    if p10_base["matches_expected"] is False:
        identity_issues.append("P10 EMA base SHA mismatch")

    passed = not identity_issues
    result = {
        "protocol_id": prereg["protocol_id"],
        "status": "PASS" if passed else "BLOCKED_IDENTITY",
        "identity_issues": identity_issues,
        "hard_limits": {
            "new_optimizer_updates": 0,
            "new_fid_evaluations": 0,
            "P10_to_P17_artifacts_modified": False,
            "checkpoint_files_written": False,
        },
        "authorized_gpu": p.authorized_gpu_status(),
        "p10_base": p10_base,
        "models": models,
        "p10_ema_teachers": teachers,
        "p17_training": p17_training,
        "p11_historical_p50": {
            "result_path": str(p.P11_RESULT.resolve()), "result_sha256": p.sha256_file(p.P11_RESULT),
            "fid": p11_result.get("fid"), "model_sha256": p11_result.get("model_sha256"),
            "samples": p11_result.get("samples"), "protocol": p11_result.get("protocol"),
            "scheduler_config": p11_result.get("scheduler_config"), "scheduler_config_sha256": p11_result.get("scheduler_config_sha256"),
            "fid_reference_sha256": p11_result.get("fid_reference_sha256"), "noise_hashes_path": str(p11_noise_path.resolve()),
            "noise_hashes_file_sha256": p.sha256_file(p11_noise_path), "noise_hash_count": len(p11_noise),
        },
        "p17_p50": p17_fid_records,
        "p11_to_p17_fid_differences": {
            "A_minus_P11": p17_fid_records["A"]["fid"] - p11_result["fid"],
            "B_minus_P11": p17_fid_records["B"]["fid"] - p11_result["fid"],
            "B_minus_A": p17_fid_records["B"]["fid"] - p17_fid_records["A"]["fid"],
        },
    }
    p.write_json(p.OUT / "evidence/identity_audit.json", result)
    registry = {
        "p10_base": p10_base,
        "p10_experts": [t.get("checkpoint") for t in teachers],
        "p11_student": models.get("P11", {}).get("checkpoint"),
        "p17_A": models.get("A", {}).get("checkpoint"),
        "p17_B": models.get("B", {}).get("checkpoint"),
        "p11_fid_reference": file_record_if_exists(p.REFERENCE),
        "P11_P50_noise_hashes": file_record_if_exists(p11_noise_path),
        "P17_A_P50_noise_hashes": file_record_if_exists(Path(p17_fid_records["A"]["noise_hashes_path"])),
        "P17_B_P50_noise_hashes": file_record_if_exists(Path(p17_fid_records["B"]["noise_hashes_path"])),
    }
    p.write_json(p.OUT / "data/asset_hash_registry.json", registry)
    schema_doc = {name: p.sha256_json(s) for name, s in schemas.items()}
    p.write_json(p.OUT / "evidence/identity/state_schema_sha256.json", schema_doc)
    return result


def file_record_if_exists(path: Path):
    return p.file_record(path) if path.is_file() else {"path": str(path), "status": "MISSING"}


def run_training_windows() -> dict:
    rows_out = []
    audit = {"variants": {}, "fid_context": {}}
    windows = [(1, 100), (101, 500), (501, 1000), (1001, 1500), (1501, 2000), (1901, 2000)]
    for variant in ("A", "B"):
        log_path = p.P17_TRAIN[variant] / "update_log.jsonl"
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        variant_rows = []
        for first, last in windows:
            selected = [r for r in rows if first <= int(r["update"]) <= last]
            if not selected:
                continue
            noise = np.asarray([float(r["noise_mse"]) for r in selected], dtype=np.float64)
            kd = np.asarray([float(r["kd_mse"]) for r in selected], dtype=np.float64)
            total = np.asarray([float(r["loss"]) for r in selected], dtype=np.float64)
            lr = np.asarray([float(r["lr_used"]) for r in selected], dtype=np.float64)
            ratio = (0.25 * kd) / np.maximum(noise, np.finfo(np.float64).tiny)
            row = {
                "variant": variant, "update_start": first, "update_end": last, "updates": len(selected),
                "noise_mse_mean": float(noise.mean()), "noise_mse_min": float(noise.min()), "noise_mse_max": float(noise.max()),
                "kd_mse_mean": float(kd.mean()), "kd_mse_min": float(kd.min()), "kd_mse_max": float(kd.max()),
                "loss_mean": float(total.mean()), "loss_min": float(total.min()), "loss_max": float(total.max()),
                "weighted_kd_over_noise_ratio_mean": float(ratio.mean()),
                "weighted_kd_over_noise_ratio_label": "0.25*KD_MSE/noise_MSE; loss-scale ratio, not gradient ratio",
                "lr_mean": float(lr.mean()), "lr_min": float(lr.min()), "lr_max": float(lr.max()),
            }
            rows_out.append(row)
            variant_rows.append(row)
        all_lr = np.asarray([float(r["lr_used"]) for r in rows], dtype=np.float64)
        audit["variants"][variant] = {
            "update_log_sha256": p.sha256_file(log_path), "rows": len(rows),
            "lr_peak": float(all_lr.max()), "lr_first": float(all_lr[0]), "lr_last": float(all_lr[-1]),
            "lr_peak_update": int(rows[int(all_lr.argmax())]["update"]),
            "gradient_norm_recorded": any("gradient_norm" in r for r in rows),
            "loss_windows": variant_rows,
        }

    csv_path = p.OUT / "data/update_window_summary.csv"
    import csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    p.write_json(p.OUT / "evidence/logs/training_window_summary.json", audit)
    return audit


def run_state_deltas() -> dict:
    models = {}
    named_params = {}
    for name, path in p.MODEL_PATHS.items():
        model = torch.load(path, map_location="cpu")
        models[name] = model
        named_params[name] = dict(model.named_parameters())

    module_rows = []
    full_summaries = {}
    for endpoint in ("A", "B"):
        base, final = named_params["P11"], named_params[endpoint]
        if set(base) != set(final):
            raise RuntimeError(f"Parameter name mismatch P11->{endpoint}")
        family_acc = {"backbone": {"d2": 0.0, "base2": 0.0, "count": 0}, "projection": {"d2": 0.0, "base2": 0.0, "count": 0}}
        module_acc = {}
        max_abs = 0.0
        global_dot = 0.0
        global_b2 = 0.0
        global_f2 = 0.0
        for key in sorted(base):
            x = base[key].detach().to(torch.float64)
            y = final[key].detach().to(torch.float64)
            d = y - x
            family = "projection" if "adapter_list." in key else "backbone"
            f = family_acc[family]
            f["d2"] += float(d.square().sum())
            f["base2"] += float(x.square().sum())
            f["count"] += x.numel()
            global_dot += float((x * y).sum())
            global_b2 += float(x.square().sum())
            global_f2 += float(y.square().sum())
            local_max = float(d.abs().max()) if d.numel() else 0.0
            max_abs = max(max_abs, local_max)
            module_name = key.rsplit(".", 1)[0] if "." in key else key
            acc = module_acc.setdefault(module_name, {"d2": 0.0, "base2": 0.0, "dot": 0.0, "max_abs": 0.0, "count": 0, "family": family})
            acc["d2"] += float(d.square().sum())
            acc["base2"] += float(x.square().sum())
            acc["dot"] += float((x * y).sum())
            acc["max_abs"] = max(acc["max_abs"], local_max)
            acc["count"] += x.numel()
        for module, acc in module_acc.items():
            dnorm = math.sqrt(acc["d2"])
            bnorm = math.sqrt(acc["base2"])
            fnorm2 = max(acc["base2"] + acc["d2"] + 2 * acc["dot"], 0.0)
            fnorm = math.sqrt(fnorm2)
            cosine = acc["dot"] / (bnorm * fnorm) if bnorm and fnorm else None
            module_rows.append({
                "endpoint": endpoint, "module": module, "family": acc["family"], "parameter_count": acc["count"],
                "delta_l2": dnorm, "relative_delta_l2": dnorm / bnorm if bnorm else None,
                "max_abs_delta": acc["max_abs"], "cosine_to_P11": cosine,
            })
        overall_dn = math.sqrt(sum(v["d2"] for v in family_acc.values()))
        overall_bn = math.sqrt(sum(v["base2"] for v in family_acc.values()))
        overall_fn = math.sqrt(max(global_f2, 0.0))
        summary = {"endpoint": endpoint, "parameter_count": sum(v["count"] for v in family_acc.values()),
                   "delta_l2": overall_dn, "relative_delta_l2": overall_dn / overall_bn,
                   "max_abs_delta": max_abs,
                   "cosine_to_P11": global_dot / (overall_bn * overall_fn),
                   "families": {}}
        for family, item in family_acc.items():
            dn, bn = math.sqrt(item["d2"]), math.sqrt(item["base2"])
            summary["families"][family] = {"parameter_count": item["count"], "delta_l2": dn, "relative_delta_l2": dn / bn if bn else None}

        base_state = models["P11"].state_dict()
        final_state = models[endpoint].state_dict()
        params_set = set(base)
        changed_non_parameter = []
        for key in sorted(set(base_state) - params_set):
            x, y = base_state[key], final_state[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                changed_non_parameter.append({"key": key, "schema_mismatch": True})
            elif not torch.equal(x, y):
                changed_non_parameter.append({"key": key, "schema_mismatch": False,
                                              "max_abs_delta": float((x.float() - y.float()).abs().max())})
        summary["non_parameter_state_differences"] = changed_non_parameter
        full_summaries[endpoint] = summary
    module_rows.sort(key=lambda row: (row["endpoint"], -row["delta_l2"], row["module"]))
    import csv
    csv_path = p.OUT / "data/module_delta.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(module_rows[0].keys()))
        writer.writeheader()
        writer.writerows(module_rows)
    p.write_json(p.OUT / "evidence/weight_delta_audit.json", {
        "models": {name: {"checkpoint": p.file_record(path, p.EXPECTED_MODEL_SHA[name]),
                          "state_values_sha256": p.c.state_digest(models[name]),
                          "state_tensor_count": len(models[name].state_dict()),
                          "parameter_count": sum(v.numel() for v in models[name].parameters())}
                   for name, path in p.MODEL_PATHS.items()},
        "p11_to_endpoint": full_summaries,
        "module_count": len(module_rows),
        "module_delta_csv": str(csv_path.resolve()),
        "top20_modules": {endpoint: [row for row in module_rows if row["endpoint"] == endpoint][:20] for endpoint in ("A", "B")},
    })
    return full_summaries


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("identity", "all"):
        result = run_identity()
        print("identity_status=" + result["status"])
        if result["status"] != "PASS":
            raise SystemExit(2)
    if mode in ("training", "all"):
        run_training_windows()
        run_state_deltas()
        print("training_and_parameter_audit=COMPLETE")


if __name__ == "__main__":
    main()
