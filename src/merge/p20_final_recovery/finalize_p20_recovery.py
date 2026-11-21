#!/usr/bin/env python3
"""Assemble the five-point P20 final report after the authorized s=.25 FID recovery."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import p20_common as c


FINAL = c.ROOT / "deliverables/DEME_P20_FINAL_ACCEPTANCE_20261121"
CELL025 = c.OUT / "runs/evaluations/scale_s0p25_P50_confirm50000_seed20261024"
CELL075 = c.OUT / "runs/evaluations/scale_s0p75_P50_confirm50000_seed20261024"
EXPECTED_S025_SHA = "9aa7796b01fc006e510923cb0d47e54a9b545657041c17ff2a0a4e33c975bd8b"
EXPECTED_REF_SHA = "c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043"
EXPECTED_PARTIAL_ZIP_SHA = "3c62e64c466bcfbff50139794f0ab6ee256b34a85b12ca29a0b4d39eea9a6750"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def read(path: Path):
    return c.load_json(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_evidence(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def add_record(records: list[dict], path: Path, label: str | None = None) -> None:
    records.append({"label": label or path.name, "path": str(path),
                    "bytes": path.stat().st_size, "sha256": sha256_file(path)})


def main() -> int:
    preflight = read(FINAL / "data/s025_readonly_preflight.json")
    invocation = read(FINAL / "results/s025_fid_invocation.json")
    recovery_result = read(FINAL / "results/s025_fid_raw_result.json")
    require(preflight.get("status") == "PASS_READY_FOR_SINGLE_FID_RECOVERY",
            "s=0.25 read-only sample preflight is not PASS")
    require(invocation.get("status") == "COMPLETE" and invocation.get("attempt") == 1,
            "The authorized recovery FID invocation did not complete exactly once")
    require(recovery_result.get("status") == "completed" and recovery_result.get("scale") == 0.25,
            "Recovery FID result is missing or does not identify s=0.25")
    require(recovery_result.get("fid") == invocation.get("fid"), "FID invocation/result values differ")
    require(recovery_result.get("model_sha256") == EXPECTED_S025_SHA
            and invocation.get("model_sha256") == EXPECTED_S025_SHA,
            "Recovery FID model identity mismatch")
    require(recovery_result.get("fid_reference_sha256") == EXPECTED_REF_SHA,
            "Recovery FID reference SHA mismatch")
    require(recovery_result.get("samples") == c.SAMPLES
            and recovery_result.get("noise_matching_batches") == c.BATCHES,
            "Recovery FID result does not record complete sample/noise budgets")
    require(invocation.get("temporary_directory") == "/dev/shm/p20_tmp"
            and invocation.get("num_workers") == 2 and invocation.get("fid_batch_size") == 32,
            "Recovery FID runtime path/helper settings differ from the authorized fix")

    old_failure_path = CELL025 / "failure.json"
    old_invocation_path = CELL025 / "fid_invocation.json"
    require(sha256_file(old_failure_path) == preflight["preserved_original_failure"]["failure_json_sha256"],
            "Original s=0.25 failure record changed during recovery")
    require(sha256_file(old_invocation_path) == preflight["preserved_original_failure"]["failed_invocation_sha256"],
            "Original s=0.25 failed invocation was modified during recovery")
    require(read(old_invocation_path).get("status") == "FAILED_NO_SCORE",
            "Original failed call must remain labeled FAILED_NO_SCORE")

    old_partial_zip = c.ROOT / "deliverables/DEME_P20_MERGE_SCALE_ABLATION_FAIL_STOP_20261120.zip"
    old_partial_sidecar = old_partial_zip.with_suffix(old_partial_zip.suffix + ".sha256")
    require(sha256_file(old_partial_zip) == EXPECTED_PARTIAL_ZIP_SHA,
            "Historical partial fail-stop ZIP changed")
    require(old_partial_sidecar.read_text(encoding="utf-8").split()[0] == EXPECTED_PARTIAL_ZIP_SHA,
            "Historical partial ZIP sidecar changed")

    stage0_path = c.OUT / "data/stage0_audit.json"
    stage1_path = c.OUT / "data/stage1_merge_audit.json"
    stage2_path = c.OUT / "data/stage2_forward_gate.json"
    stage0, stage1, stage2 = read(stage0_path), read(stage1_path), read(stage2_path)
    require(stage0.get("status") == "PASS" and stage1.get("status") == "PASS_CPU_MERGES_GPU_FORWARD_PENDING"
            and stage2.get("status") == "PASS", "Original P20 identity/merge/forward gates are not PASS")
    require(stage1["new_s0p25"]["model_sha256"] == EXPECTED_S025_SHA,
            "Original merge audit does not identify the recovered s=0.25 model")

    result075_path = CELL075 / "result.json"
    result075 = read(result075_path)
    invocation075 = read(CELL075 / "fid_invocation.json")
    require(result075.get("status") == "completed" and result075.get("fid") == invocation075.get("fid")
            and invocation075.get("status") == "COMPLETE", "P20 s=0.75 result is not complete")
    require(result075.get("noise_matching_batches") == c.BATCHES
            and result075.get("noise_hash_count") == c.BATCHES,
            "P20 s=0.75 noise pairing is incomplete")
    noise075 = read(CELL075 / "noise_bank_hashes.json")["noise_sha256_by_batch"]
    historical_noise = read(c.P11_NOISE)["noise_sha256_by_batch"]
    require(noise075 == historical_noise, "s=0.75 noise bank changed from historical P11")

    anchors = stage0["historical_P50_anchors"]
    points = [
        {"base": "P10 VainF EMA", "method": "P10 VainF EMA base (zero task-vector scale)", "scale": 0.0,
         "expert_weight_each": 0.0, "model_checkpoint_sha256": anchors["0.0"]["model"]["sha256"],
         "protocol": "P50 leading DDIM, 50K, seed 20261024", "samples": c.SAMPLES,
         "fid": float(anchors["0.0"]["fid"]),
         "origin": "historical P8 translated EMA probe; stage0 verifies bitwise identity with P10 VainF EMA base",
         "original_result_json": anchors["0.0"]["result"]["path"],
         "noise_hash_pairing": "3125/3125 historical common bank", "status": "REUSED_VERIFIED"},
        {"base": "P10 VainF EMA", "method": "Fixed four-expert Task Vector", "scale": 0.25,
         "expert_weight_each": 0.0625, "model_checkpoint_sha256": EXPECTED_S025_SHA,
         "protocol": "P50 leading DDIM, 50K, seed 20261024", "samples": c.SAMPLES,
         "fid": float(recovery_result["fid"]), "origin": "P20 s=0.25 FID technical recovery",
         "original_result_json": str(FINAL / "results/s025_fid_raw_result.json"),
         "noise_hash_pairing": "3125/3125", "status": "COMPLETE_RECOVERY"},
        {"base": "P10 VainF EMA", "method": "Fixed four-expert Task Vector", "scale": 0.5,
         "expert_weight_each": 0.125, "model_checkpoint_sha256": c.EXPECTED_P11_S05_SHA,
         "protocol": "P50 leading DDIM, 50K, seed 20261024", "samples": c.SAMPLES,
         "fid": float(anchors["0.5"]["fid"]), "origin": "historical P11 P50",
         "original_result_json": anchors["0.5"]["result"]["path"],
         "noise_hash_pairing": "3125/3125 historical common bank", "status": "REUSED_VERIFIED"},
        {"base": "P10 VainF EMA", "method": "Fixed four-expert Task Vector", "scale": 0.75,
         "expert_weight_each": 0.1875, "model_checkpoint_sha256": result075["model_sha256"],
         "protocol": "P50 leading DDIM, 50K, seed 20261024", "samples": c.SAMPLES,
         "fid": float(result075["fid"]), "origin": "P20 new P50-50K",
         "original_result_json": str(result075_path),
         "noise_hash_pairing": "3125/3125", "status": "COMPLETE"},
        {"base": "P10 VainF EMA", "method": "P10 Equal four-expert merge", "scale": 1.0,
         "expert_weight_each": 0.25, "model_checkpoint_sha256": c.EXPECTED_P10_S1_SHA,
         "protocol": "P50 leading DDIM, 50K, seed 20261024", "samples": c.SAMPLES,
         "fid": float(anchors["1.0"]["fid"]), "origin": "historical P10 Equal P50",
         "original_result_json": anchors["1.0"]["result"]["path"],
         "noise_hash_pairing": "3125/3125 historical common bank", "status": "REUSED_VERIFIED"},
    ]
    points.sort(key=lambda item: item["scale"])
    best = min(points, key=lambda item: item["fid"])
    adjacent = []
    for left, right in zip(points, points[1:]):
        delta = right["fid"] - left["fid"]
        adjacent.append({"from_scale": left["scale"], "to_scale": right["scale"],
                         "from_fid": left["fid"], "to_fid": right["fid"],
                         "signed_delta": delta, "absolute_delta": abs(delta),
                         "relative_percent_from_left": delta / left["fid"] * 100.0})
    fid_by_scale = {item["scale"]: item["fid"] for item in points}
    delta_025_vs_05 = fid_by_scale[0.25] - fid_by_scale[0.5]
    delta_025_vs_10 = fid_by_scale[0.25] - fid_by_scale[1.0]
    summary = {
        "status": "COMPLETE_WITH_TECHNICAL_RECOVERY",
        "completed_utc": c.utc_now(),
        "protocol": "P20 fixed five-point P50 FID-50K; no new model or sample generation",
        "points": points,
        "adjacent_comparisons": adjacent,
        "s_best_in_grid": best["scale"],
        "best_fid_in_grid": best["fid"],
        "grid_only_claim": True,
        "s0p25_vs_s0p5_fid_delta": delta_025_vs_05,
        "s0p25_vs_s1p0_fid_delta": delta_025_vs_10,
        "recovery": {
            "original_p20_call": "FAILED_NO_SCORE; retained unchanged",
            "authorized_recovery_calls": 1,
            "recovery_fid": recovery_result["fid"],
            "recovery_tempdir": "/dev/shm/p20_tmp",
            "same_historical_fid_helper": True,
            "fid_batch_size": 32,
            "num_workers": 2,
            "images_regenerated": 0,
        },
        "original_p20_partial_zip_sha256": EXPECTED_PARTIAL_ZIP_SHA,
        "new_p50_fid_attempts_in_original_p20": 2,
        "recovery_fid_calls": 1,
        "new_p50_fid_scores_completed_including_recovery": 2,
        "new_p100_fid_calls": 0,
        "optimizer_updates": 0,
        "P21_started": False,
        "interpretation_limit": "Best point is only the observed minimum on the preregistered five-point grid for this fixed EMA expert set, sampler and seed; it is not a continuous-scale optimum or multi-seed claim.",
    }
    data_json = FINAL / "data/p20_fid_scale_curve.json"
    data_csv = FINAL / "data/p20_fid_scale_curve.csv"
    c.atomic_json(data_json, summary)
    with data_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0].keys()))
        writer.writeheader()
        writer.writerows(points)

    plot_path = FINAL / "figures/p20_fid_vs_scale.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1800, 1200
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    def font(size: int):
        return ImageFont.truetype(str(font_path), size) if font_path.is_file() else ImageFont.load_default()
    title_font, label_font, tick_font = font(44), font(29), font(25)
    left, right, top, bottom = 210, 1650, 175, 930
    y_min, y_max = 5.0, 7.5
    x_pos = lambda scale: left + int(scale * (right - left))
    y_pos = lambda value: top + int((y_max - value) / (y_max - y_min) * (bottom - top))
    draw.text((left, 45), "DeMe-P20 fixed four-expert merge scale", fill="#101828", font=title_font)
    for tick in [5.0, 5.5, 6.0, 6.5, 7.0, 7.5]:
        y = y_pos(tick)
        draw.line((left, y, right, y), fill="#EAECF0", width=2)
        draw.text((left - 78, y - 16), f"{tick:.1f}", fill="#475467", font=tick_font)
    draw.line((left, top, left, bottom), fill="#344054", width=3)
    draw.line((left, bottom, right, bottom), fill="#344054", width=3)
    for row in points:
        x = x_pos(row["scale"])
        draw.line((x, bottom, x, bottom + 12), fill="#344054", width=2)
        label = f"{row['scale']:g}"
        box = draw.textbbox((0, 0), label, font=tick_font)
        draw.text((x - (box[2] - box[0]) / 2, bottom + 22), label, fill="#475467", font=tick_font)
    coords = [(x_pos(row["scale"]), y_pos(row["fid"])) for row in points]
    draw.line(coords, fill="#667085", width=5)
    for row, (x, y) in zip(points, coords):
        if row["scale"] in (0.0, 0.5, 1.0):
            draw.ellipse((x - 13, y - 13, x + 13, y + 13), fill="#344054", outline="#344054", width=3)
        else:
            color = "#175CD3" if row["scale"] == 0.25 else "#DC6803"
            if row["scale"] == 0.25:
                draw.ellipse((x - 15, y - 15, x + 15, y + 15), fill="white", outline=color, width=5)
            else:
                draw.rectangle((x - 14, y - 14, x + 14, y + 14), fill="white", outline=color, width=5)
        draw.text((x - 42, y - 48), f"{row['fid']:.3f}", fill="#101828", font=tick_font)
    draw.text((left + 430, 1010), "Task-vector merge scale s", fill="#344054", font=label_font)
    draw.text((left, 1080), "P50 FID-50K (lower is better)  |  Preregistered five-point grid", fill="#475467", font=label_font)
    y_label = Image.new("RGBA", (710, 55), (255, 255, 255, 0))
    ImageDraw.Draw(y_label).text((4, 5), "P50 FID-50K (lower is better)", fill="#344054", font=label_font)
    image.paste(y_label.rotate(90, expand=True), (25, 275), y_label.rotate(90, expand=True))
    image.save(plot_path, format="PNG", dpi=(300, 300), optimize=True)

    best_sentence = (f"预设五点中观测到的最低 FID 为 s={best['scale']:g}（FID={best['fid']:.10f}）。"
                     "这只表示本固定网格上的最低观测值，不代表连续缩放系数全局最优。")
    report = FINAL / "P20_FINAL_REPORT.md"
    report.write_text(
        "# DeMe-P20 五点合并尺度最终报告\n\n"
        "## 结果\n\n"
        "本报告使用固定 P10 VainF EMA base 与同四支专家、P50 leading 50-step DDIM、seed 20261024。s=0 的历史 P8 translated EMA probe 与 P10 base 的 328 个张量逐位一致。s=0.25 使用原 P20 已生成样图，仅补做一次 FID。\n\n"
        "| s | 每专家权重 | P50 FID-50K | 来源 |\n|---:|---:|---:|---|\n"
        + "".join(f"| {row['scale']:g} | {row['expert_weight_each']:.4f} | {row['fid']:.10f} | {row['origin']} |\n"
                  for row in points)
        + "\n"
        + best_sentence + "\n\n"
        + f"s=0.25 相对 s=0.5 的 FID 差为 {delta_025_vs_05:+.10f}；相对 s=1.0 的 FID 差为 {delta_025_vs_10:+.10f}（负值表示 s=0.25 更低）。\n\n"
        "## s=0.25 技术补全记录\n\n"
        "原 P20 的首个 FID invocation 因 DataLoader 临时 Unix socket 路径过长，在首个特征 batch 前失败；原 `FAILED_NO_SCORE` 与异常日志保持原样。本次根据新的用户授权，使用完全相同的 P20 PNG、reference、P10/P11 FID helper、Inception pool3/2048D、FID batch 32 和 `num_workers=2`，仅将 Python multiprocessing 临时目录设置为 `/dev/shm/p20_tmp`，成功调用一次。没有重新生成图片。\n\n"
        "现有 s=0.25 样图为 50,000 张可完整解码的 32×32 RGB PNG；3,125 个 batch artifact 与 marker 一致，3,125 个噪声哈希逐项匹配 P11 历史 bank。模型 SHA 与 P20 s=0.25 合并审计一致。\n\n"
        "## 科研解释与限制\n\n"
        "五点结果支持描述这套固定四专家 EMA Task Vector 合并在已测 P50 网格上的 FID 变化。该网格不支持连续尺度全局最优结论；s=0.5 曾基于 P50 历史结果选定，单训练 seed 也不能说明跨 seed 稳健性。P100 未新增。\n\n"
        "补救新增 1 次 s=0.25 FID，原 P20 两个候选共尝试 2 次、其中 s=0.25 首次失败且 s=0.75 成功；加入本次补救后，得到 2 个有效新 FID 分数。训练更新=0，样图重生成=0，P100=0，P21 未启动。\n\n"
        "原 P20 部分失败 ZIP继续保留于 `evidence/original_p20_partial_fail_stop.zip`，其 SHA256 sidecar 同目录保存；reference 的 SHA256 和路径记录在模型与补救审计中。所有补救与最终验收证据位于本独立文件夹。\n",
        encoding="utf-8",
    )

    # Copy frozen protocol snapshots and evidence into this independent final folder.
    evidence_files = [
        (c.OUT / "protocol/P20_PREREGISTRATION.json", FINAL / "protocol/P20_PREREGISTRATION.json"),
        (c.OUT / "protocol/P20_完整任务书.md", FINAL / "protocol/P20_完整任务书.md"),
        (c.OUT / "protocol/P20_验收清单.md", FINAL / "protocol/P20_验收清单.md"),
        (c.OUT / "protocol/P20_USER_GPU_AMENDMENT_20261120.md", FINAL / "protocol/P20_USER_GPU_AMENDMENT_20261120.md"),
        (c.OUT / "protocol/P20_FID_PATH_RECOVERY_20261120.md", FINAL / "protocol/P20_FID_PATH_RECOVERY_20261120.md"),
        (c.OUT / "data/stage0_audit.json", FINAL / "evidence/p20_stage0_audit.json"),
        (c.OUT / "data/stage1_merge_audit.json", FINAL / "evidence/p20_stage1_merge_audit.json"),
        (c.OUT / "data/stage2_forward_gate.json", FINAL / "evidence/p20_stage2_forward_gate.json"),
        (c.OUT / "data/fid_inception_weight.json", FINAL / "evidence/fid_inception_weight.json"),
        (c.OUT / "data/historical_noise_bank_pairing.json", FINAL / "evidence/historical_noise_bank_pairing.json"),
        (c.OUT / "runs/evaluations/scale_s0p25_P50_confirm50000_seed20261024/config.json",
         FINAL / "evidence/s025_original_p20_config.json"),
        (c.OUT / "runs/evaluations/scale_s0p25_P50_confirm50000_seed20261024/batch_artifacts.jsonl",
         FINAL / "evidence/s025_batch_artifacts.jsonl"),
        (c.OUT / "runs/evaluations/scale_s0p25_P50_confirm50000_seed20261024/noise_bank_hashes.json",
         FINAL / "evidence/s025_p20_noise_hashes.json"),
        (old_failure_path, FINAL / "evidence/original_s025_failure.json"),
        (old_invocation_path, FINAL / "evidence/original_s025_failed_invocation.json"),
        (c.OUT / "runs/evaluations/scale_s0p25_P50_confirm50000_seed20261024/status.json",
         FINAL / "evidence/original_s025_cell_status.json"),
        (CELL075 / "result.json", FINAL / "evidence/p20_s075_result.json"),
        (CELL075 / "fid_invocation.json", FINAL / "evidence/p20_s075_fid_invocation.json"),
        (CELL075 / "noise_bank_hashes.json", FINAL / "evidence/p20_s075_noise_hashes.json"),
        (c.P11_NOISE, FINAL / "evidence/p11_historical_noise_hashes.json"),
        (c.P11_S05_RESULT, FINAL / "evidence/p11_historical_s05_result.json"),
        (c.P10_S1_RESULT, FINAL / "evidence/p10_historical_s10_result.json"),
        (c.P8_RAW_RESULT, FINAL / "evidence/p8_historical_raw_result.json"),
        (c.P10_MERGE_HELPER, FINAL / "evidence/pinned_p10_evaluate_and_merge.py"),
        (c.P11_SAMPLER, FINAL / "evidence/pinned_p11_sampling.py"),
        (old_partial_zip, FINAL / "evidence/original_p20_partial_fail_stop.zip"),
        (old_partial_sidecar, FINAL / "evidence/original_p20_partial_fail_stop.zip.sha256"),
        (FINAL / "protocol/RECOVERY_AUTHORIZATION_AND_SCOPE.md", FINAL / "protocol/RECOVERY_AUTHORIZATION_AND_SCOPE.md"),
        (FINAL / "scripts/verify_existing_s025.py", FINAL / "scripts/verify_existing_s025.py"),
        (FINAL / "scripts/run_s025_fid_recovery.py", FINAL / "scripts/run_s025_fid_recovery.py"),
        (FINAL / "scripts/run_s025_fid_recovery.sh", FINAL / "scripts/run_s025_fid_recovery.sh"),
        (FINAL / "scripts/finalize_p20_recovery.py", FINAL / "scripts/finalize_p20_recovery.py"),
        (FINAL / "data/s025_readonly_preflight.json", FINAL / "data/s025_readonly_preflight.json"),
        (FINAL / "results/s025_fid_invocation.json", FINAL / "results/s025_fid_invocation.json"),
        (FINAL / "results/s025_fid_raw_result.json", FINAL / "results/s025_fid_raw_result.json"),
        (FINAL / "logs/s025_fid_recovery.log", FINAL / "logs/s025_fid_recovery.log"),
        (data_json, data_json), (data_csv, data_csv), (plot_path, plot_path), (report, report),
    ]
    for source, target in evidence_files:
        if source.resolve() == target.resolve():
            require(source.is_file(), f"Expected final artifact missing: {source}")
        else:
            copy_evidence(source, target)

    # The original full P20 runner trace is preserved for failure/recovery provenance.
    runner_log_copy = FINAL / "evidence/original_p20_runner.log"
    copy_evidence(c.OUT / "logs/p20_runner.log", runner_log_copy)

    base_and_experts = {
        "p10_ema_base": c.file_record(c.BASE_CKPT, c.EXPECTED_BASE_SHA),
        "p8_source_ema": c.file_record(c.P8_EMA / "unet/diffusion_pytorch_model.bin", c.EXPECTED_SOURCE_EMA_SHA),
        "s025_model": c.file_record(c.OUT / "runs/merges/scale_s0p25/diffusion_pytorch_model.bin", EXPECTED_S025_SHA),
        "s075_model": c.file_record(c.OUT / "runs/merges/scale_s0p75/diffusion_pytorch_model.bin",
                                    stage1["new_s0p75"]["model_sha256"]),
        "p11_s05_model": c.file_record(c.P11_S05_CKPT, c.EXPECTED_P11_S05_SHA),
        "p10_s10_model": c.file_record(c.P10_S1_CKPT, c.EXPECTED_P10_S1_SHA),
        "p10_merge_source": c.file_record(c.P10_MERGE_HELPER, c.EXPECTED_P10_HELPER_SHA),
        "p11_sampler_source": c.file_record(c.P11_SAMPLER, c.EXPECTED_P11_SAMPLER_SHA),
        "fid_reference": c.file_record(c.REFERENCE, EXPECTED_REF_SHA),
        "original_p20_failure": c.file_record(old_failure_path),
        "original_p20_failed_invocation": c.file_record(old_invocation_path),
        "original_p20_partial_zip": c.file_record(old_partial_zip, EXPECTED_PARTIAL_ZIP_SHA),
    }
    audit = {
        "status": "PASS_FINAL_RECOVERY_AUDIT",
        "created_utc": c.utc_now(),
        "p20_base_and_models": base_and_experts,
        "s025_sample_preflight": preflight,
        "s025_recovery_invocation": invocation,
        "s025_recovery_result": recovery_result,
        "s075_p20_result": result075,
        "historical_points_verified_by_original_stage0": stage0["historical_P50_anchors"],
        "p20_partial_package_remains_unchanged": True,
        "p10_p19_files_modified": False,
        "training_updates": 0,
        "image_regeneration": 0,
        "new_p100_calls": 0,
        "new_scale_search": 0,
        "p21_started": False,
    }
    audit_path = FINAL / "data/model_noise_identity_and_recovery_audit.json"
    c.atomic_json(audit_path, audit)

    master_index = FINAL / "00_ARTIFACT_INDEX.md"
    master_index.write_text(
        "# DeMe-P20 最终验收索引\n\n"
        "状态：**五点 P50 结果已完成（s=0.25 经单次技术补算）**。P20 首次 s=0.25 FID 的失败记录保留；本目录的 recovery invocation 是独立的一次授权补算。\n\n"
        "## 主要文件\n\n"
        "- `P20_FINAL_REPORT.md`：五点 FID、网格内最佳点、对照和结论边界。\n"
        "- `data/p20_fid_scale_curve.csv` 与 `.json`：五点原始比较与相邻差值。\n"
        "- `results/s025_fid_raw_result.json`、`results/s025_fid_invocation.json`：本次唯一补算的原始分数与调用记录。\n"
        "- `data/s025_readonly_preflight.json`：50,000 张现有图片、batch artifact、噪声和模型身份核验。\n"
        "- `evidence/original_s025_failure.json` 与 `evidence/original_s025_failed_invocation.json`：原失败记录的只读副本。\n"
        "- `data/model_noise_identity_and_recovery_audit.json`：模型哈希、噪声配对与历史证据登记。\n"
        "- `figures/p20_fid_vs_scale.png`：五点实测曲线。\n"
        "- `package/DEME_P20_FINAL_ACCEPTANCE_20261121.zip` 与同名 `.sha256`：精简验收包及实际 SHA256。\n\n"
        "原 P20 部分失败 ZIP 保留在 `deliverables/DEME_P20_MERGE_SCALE_ABLATION_FAIL_STOP_20261120.zip`，本验收目录内也有其字节级副本与 SHA 记录。ZIP 不含 50,000 张 PNG 或模型大文件。\n",
        encoding="utf-8",
    )

    # Hash all final folder artifacts before creating the ZIP; exclude the package itself.
    registry_entries = []
    for path in sorted(FINAL.rglob("*")):
        rel = path.relative_to(FINAL)
        if (not path.is_file() or "package" in rel.parts
                or rel.as_posix() in {"data/final_package_record.json", "data/evidence_registry.json"}):
            continue
        registry_entries.append({"path": str(rel),
                                 "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    registry_path = FINAL / "data/evidence_registry.json"
    c.atomic_json(registry_path, {"status": "PASS", "created_utc": c.utc_now(),
                                  "files": registry_entries})

    package_dir = FINAL / "package"
    package_dir.mkdir(parents=True, exist_ok=True)
    archive = package_dir / "DEME_P20_FINAL_ACCEPTANCE_20261121.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(FINAL.rglob("*")):
            rel = path.relative_to(FINAL)
            if (not path.is_file() or "package" in rel.parts
                    or rel.as_posix() == "data/final_package_record.json"):
                continue
            zf.write(path, rel.as_posix())
    with zipfile.ZipFile(archive) as zf:
        require(zf.testzip() is None, "Final ZIP CRC verification failed")
    archive_sha = sha256_file(archive)
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    sidecar.write_text(f"{archive_sha}  {archive.name}\n", encoding="utf-8")
    with zipfile.ZipFile(archive) as packaged_zip:
        included_file_count = len(packaged_zip.infolist())
    package_record = {
        "status": "PASS",
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": archive_sha,
        "sidecar": str(sidecar),
        "included_file_count": included_file_count,
        "s025_fid": recovery_result["fid"],
        "s_best_in_grid": best["scale"],
        "created_utc": c.utc_now(),
    }
    c.atomic_json(FINAL / "data/final_package_record.json", package_record)
    print(json.dumps({"status": "PASS_FINAL_P20_ACCEPTANCE",
                      "s025_fid": recovery_result["fid"], "s_best_in_grid": best["scale"],
                      "best_fid": best["fid"], "zip": str(archive),
                      "zip_sha256": archive_sha,
                      "zip_files": package_record["included_file_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
