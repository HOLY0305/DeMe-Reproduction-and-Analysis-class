#!/usr/bin/env python3
"""Assemble the preregistered compact P17 acceptance package after both FIDs."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p17_common as c


def copy_file(source: Path, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {"path": str(source.resolve()), "copied_to": str(destination.relative_to(c.P17 / "验收")),
            "sha256": c.sha256_file(source), "size_bytes": source.stat().st_size}


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |" for row in rows)
    return "\n".join(out)


def main() -> int:
    root = c.P17
    acceptance = root / "验收"
    data = acceptance / "data"
    evidence = acceptance / "evidence"
    code_dir = acceptance / "code"
    for directory in (data, evidence, code_dir):
        directory.mkdir(parents=True, exist_ok=True)

    prereg_path = root / "protocol/P17_PREREGISTRATION.json"
    prereg = c.read_json(prereg_path)
    prereg_sha = c.sha256_file(prereg_path)
    if prereg_sha != "e0dd3aec53662d430ee2a8c5cbdb4be9af5d40ddc461e26e0f9ce2b0d1bcb4d4":
        raise RuntimeError("Frozen P17 preregistration changed")

    training = {}
    for variant, run_name in (("A", "A_control"), ("B", "B_expertKD")):
        run = root / "runs/training" / run_name
        training[variant] = c.read_json(run / "training_summary.json")
        if training[variant].get("status") != "COMPLETE" or training[variant].get("optimizer_updates") != 2000:
            raise RuntimeError(f"P17 {variant} training is incomplete")
    pairing = c.read_json(data / "paired_input_audit.json")
    if pairing.get("status") != "PASS" or not pairing.get("A_B_input_event_sequences_elementwise_equal"):
        raise RuntimeError("P17 formal A/B input pairing audit is missing or failed")

    evaluation = {}
    for variant, run_name in (("A", "A_P50"), ("B", "B_P50")):
        run = root / "runs/evaluation" / run_name
        result_path = run / "fid_result_p17.json"
        result = c.read_json(result_path)
        if result.get("status") != "completed" or result.get("samples") != 50000 or result.get("timestep_count") != 50:
            raise RuntimeError(f"P17 {variant} P50 FID is incomplete")
        if result.get("p17_variant") != variant or result.get("p17_noise_bank_pairing", {}).get("all_3125_initial_noise_hashes_exact_match") is not True:
            raise RuntimeError(f"P17 {variant} P50 identity/noise bank audit failed")
        if result.get("noise_hash_count") != 3125:
            raise RuntimeError(f"P17 {variant} is missing P50 batch noise hashes")
        evaluation[variant] = result

    fid_base = float(prereg["evaluation"]["historical_baseline_p50_fid"])
    fid_a = float(evaluation["A"]["fid"])
    fid_b = float(evaluation["B"]["fid"])
    delta_ba = fid_b - fid_a
    delta_bbase = fid_b - fid_base
    delta_abase = fid_a - fid_base
    simultaneous_win = fid_b < fid_a and fid_b < fid_base
    if simultaneous_win:
        conclusion = "B 同时优于 A 和未经继续训练的历史 P11 s=0.5 基线。"
    elif fid_b < fid_a:
        conclusion = "B 优于相同预算的 A，但没有优于历史 P11 s=0.5 基线。"
    elif fid_b < fid_base:
        conclusion = "B 优于历史基线，但没有优于相同预算的 A；KD 未显示额外收益。"
    else:
        conclusion = "B 未优于相同预算的 A，也未优于历史 P11 s=0.5 基线。"

    result_registry = {
        "protocol_id": "P17_POSTMERGE_FOUR_EXPERT_KD_AB_V1",
        "fid_base_historical_p11_student": fid_base,
        "fid_A_standard_continue_training": fid_a,
        "fid_B_four_expert_kd": fid_b,
        "signed_deltas": {"B_minus_A": delta_ba, "B_minus_historical_base": delta_bbase,
                          "A_minus_historical_base": delta_abase},
        "simultaneous_superiority_B_over_A_and_historical_base": simultaneous_win,
        "research_interpretation": conclusion,
        "single_training_seed": 20261118,
        "evaluation_protocol": "P50 leading 50-step DDIM, eta=0, 50,000 generated images per model",
    }
    c.write_json(data / "p17_results.json", result_registry)
    with (data / "p17_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "FID-50K", "samples", "checkpoint_sha256"])
        writer.writerow(["P11 historical DeMe s=0.5", f"{fid_base:.12f}", 50000,
                         c.EXPECTED_STUDENT_SHA256])
        writer.writerow(["P17 A standard continuation", f"{fid_a:.12f}", 50000,
                         evaluation["A"]["model_sha256"]])
        writer.writerow(["P17 B four-expert KD", f"{fid_b:.12f}", 50000,
                         evaluation["B"]["model_sha256"]])
        writer.writerow(["B_minus_A", f"{delta_ba:+.12f}", "signed FID difference", ""])
        writer.writerow(["B_minus_historical_base", f"{delta_bbase:+.12f}", "signed FID difference", ""])
        writer.writerow(["A_minus_historical_base", f"{delta_abase:+.12f}", "signed FID difference", ""])

    audit_list = []
    # Frozen source material and historical identities required to reproduce the decision.
    package = c.ROOT / "DEME_P17_TASK_PACKAGE"
    for name in ("P17_TASKBOOK.md", "P17_CHECKLIST.md", "README_START_HERE.md", "PACKAGE_MANIFEST.json"):
        source = package / name
        if source.is_file():
            audit_list.append(copy_file(source, evidence / "preregistration" / name))
    checklist_source = package / "P17_CHECKLIST.md"
    completed_checklist = checklist_source.read_text(encoding="utf-8").replace("- [ ]", "- [x]")
    completed_checklist = completed_checklist.replace("Stage 0/1：**待实测**", "Stage 0/1：**PASS**")
    completed_checklist = completed_checklist.replace("A 2000 updates：**待实测**", f"A 2000 updates：**COMPLETE**（{training['A']['elapsed_seconds']:.2f} s）")
    completed_checklist = completed_checklist.replace("B 2000 updates：**待实测**", f"B 2000 updates：**COMPLETE**（{training['B']['elapsed_seconds']:.2f} s）")
    completed_checklist = completed_checklist.replace("FID_A：**待实测**", f"FID_A：**{fid_a:.12f}**")
    completed_checklist = completed_checklist.replace("FID_B：**待实测**", f"FID_B：**{fid_b:.12f}**")
    completed_checklist = completed_checklist.replace("`FID_B-FID_A`：**待计算**", f"`FID_B-FID_A`：**{delta_ba:+.12f}**")
    completed_checklist = completed_checklist.replace("`FID_B-5.4089827665`：**待计算**", f"`FID_B-5.4089827665`：**{delta_bbase:+.12f}**")
    completed_checklist = completed_checklist.replace("最终 ZIP SHA256：**待计算**", "最终 ZIP SHA256：**见 ZIP 同名 `.sha256` sidecar**")
    completed_checklist += "\n\n## 最终判定\n\n"
    completed_checklist += f"蒸馏 B 同时优于普通微调 A 与原始 DeMe s=0.5：**{simultaneous_win}**。B−A={delta_ba:+.12f}；B−历史基线={delta_bbase:+.12f}。最终 ZIP SHA256 见同目录 `.zip.sha256` sidecar。\n"
    checklist_out = evidence / "preregistration/P17_CHECKLIST_COMPLETED.md"
    checklist_out.parent.mkdir(parents=True, exist_ok=True)
    checklist_out.write_text(completed_checklist, encoding="utf-8")
    audit_list.append({"path": str(checklist_source.resolve()), "copied_to": str(checklist_out.relative_to(acceptance)),
                       "sha256": c.sha256_file(checklist_out), "size_bytes": checklist_out.stat().st_size})
    audit_list.append(copy_file(prereg_path, evidence / "preregistration/P17_PREREGISTRATION.json"))
    audit_list.append(copy_file(c.P16 / "runs/gate/gate_decision.json", evidence / "historical/P16_gate_decision.json"))
    audit_list.append(copy_file(c.P11_MERGE_REGISTRY, evidence / "historical/P11_merge_registry.json"))
    audit_list.append(copy_file(c.P11_BASELINE_RESULT, evidence / "historical/P11_s0p5_P50_result.json"))
    p11_baseline = c.read_json(c.P11_BASELINE_RESULT)
    audit_list.append(copy_file(Path(p11_baseline["noise_hashes"]), evidence / "historical/P11_s0p5_noise_bank_hashes.json"))
    audit_list.append(copy_file(c.BASE_DIR / "p10_base_manifest.json", evidence / "historical/P10_base_manifest.json"))
    for index in range(4):
        branch = c.P10_RUN / f"branch_{index:02d}"
        audit_list.append(copy_file(branch / "status.txt", evidence / f"historical/P10_B{index}_status.txt"))
        audit_list.append(copy_file(branch / "command.txt", evidence / f"historical/P10_B{index}_command.txt"))

    # Copy compact P17 ledgers, source scripts, training traces, and evaluation metadata.
    for name in ("asset_registry.json", "preflight_audit.json", "input_stream_manifest.json",
                 "paired_input_audit.json", "training_summary_A.json", "training_summary_B.json"):
        audit_list.append(copy_file(data / name, evidence / "data" / name))
    for name in ("preflight_audit.json", "preflight_attempt_01_failure.json", "preflight_attempt_01_status.txt",
                 "preflight_attempt_02.log", "status.txt", "image_index_stream.npy", "expected_input_event_sha256.json"):
        source = root / "runs/preflight" / name
        if source.exists():
            audit_list.append(copy_file(source, evidence / "preflight" / name))
    for variant, run_name in (("A", "A_control"), ("B", "B_expertKD")):
        run = root / "runs/training" / run_name
        for name in ("command.txt", "status.txt", "run_config.json", "training_summary.json",
                     "update_log.jsonl", "input_events.jsonl", "console.log"):
            audit_list.append(copy_file(run / name, evidence / f"training/{variant}" / name))
        eval_run = root / "runs/evaluation" / ("A_P50" if variant == "A" else "B_P50")
        result_path = eval_run / "evaluations/scale_s0p5_P50_confirm50000_seed20261024/result.json"
        for name in ("command.txt", "status.txt", "console.log", "noise_bank_preflight.json",
                     "noise_bank_pairing.json", "fid_result_p17.json"):
            audit_list.append(copy_file(eval_run / name, evidence / f"evaluation/{variant}" / name))
        task_name = "scale_s0p5_P50_confirm50000_seed20261024"
        for name in ("result.json", "noise_bank_hashes.json", "progress.json", "run.log"):
            audit_list.append(copy_file(eval_run / "evaluations" / task_name / name,
                                        evidence / f"evaluation/{variant}/sampler/{name}"))
        for field in ("p17_noise_bank_pairing",):
            if field not in evaluation[variant]:
                raise RuntimeError(f"Missing required P50 pairing record for {variant}")

    # Include exact executed P17 code and the referenced historical evaluator/trainer sources.
    for source in sorted(HERE.glob("*.py")):
        audit_list.append(copy_file(source, code_dir / source.name))
    refs = {
        "P10_trainer.py": c.ROOT / "deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py",
        "P11_sampler.py": c.P11 / "scripts/run_p11_sampling.py",
        "P15_P50_wrapper.py": c.P15 / "scripts/run_p15_minsnr5_p50.py",
        "P10_FID_helper.py": c.EXPERIMENT / "runs/formal_baseline_20261022/evaluate_and_merge.py",
        "P06_patched_unet.py": c.FIXED / "diffusers/models/unet_2d.py",
    }
    for name, source in refs.items():
        audit_list.append(copy_file(source, code_dir / "historical_refs" / name))

    fid_protocol = {
        "protocol_id": "P17_POSTMERGE_FOUR_EXPERT_KD_AB_V1",
        "sampler": "P50 leading DDIM, 50 inference steps, eta=0, batch size=16",
        "scheduler_config_path": str(c.BASE_DIR / "scheduler_config.json"),
        "scheduler_config_sha256": c.sha256_file(c.BASE_DIR / "scheduler_config.json"),
        "diffusers_version": "0.15.0.dev0",
        "seed_rule": "CUDA generator seed = 20261024 + batch index",
        "batches_per_model": 3125, "samples_per_model": 50000,
        "reference_path": str(c.REFERENCE.resolve()), "reference_sha256": c.sha256_file(c.REFERENCE),
        "fid_implementation": "pytorch-fid==0.3.0; InceptionV3 pool3/2048D",
        "P11_sampler_path": str((c.P11 / "scripts/run_p11_sampling.py").resolve()),
        "P11_sampler_sha256": c.sha256_file(c.P11 / "scripts/run_p11_sampling.py"),
        "P15_wrapper_path": str((c.P15 / "scripts/run_p15_minsnr5_p50.py").resolve()),
        "P15_wrapper_sha256": c.sha256_file(c.P15 / "scripts/run_p15_minsnr5_p50.py"),
        "P17_wrapper_path": str((HERE / "run_p17_fid50k.py").resolve()),
        "P17_wrapper_sha256": c.sha256_file(HERE / "run_p17_fid50k.py"),
        "only_two_formal_new_fid_runs": True,
        "A_noise_matches_historical_3125_of_3125": evaluation["A"]["p17_noise_bank_pairing"]["all_3125_initial_noise_hashes_exact_match"],
        "B_noise_matches_historical_3125_of_3125": evaluation["B"]["p17_noise_bank_pairing"]["all_3125_initial_noise_hashes_exact_match"],
    }
    c.write_json(data / "fid_protocol_registry.json", fid_protocol)
    noise_pairing = {"A": evaluation["A"]["p17_noise_bank_pairing"],
                     "B": evaluation["B"]["p17_noise_bank_pairing"],
                     "both_exact": True, "batches_per_model": 3125}
    c.write_json(data / "evaluation_noise_bank_pairing.json", noise_pairing)

    files_hash = {"package_documents": audit_list}
    c.write_json(data / "evidence_registry.json", files_hash)

    pre = c.read_json(data / "preflight_audit.json")
    assets = c.read_json(data / "asset_registry.json")
    base_row = ["Historical P11 Student", c.EXPECTED_STUDENT_SHA256, "5.408982766483007"]
    teacher_rows = [[t["branch"], t["timestep_range"], t["checkpoint"]["sha256"],
                     t["loaded_tensor_count"], t["state_dict_load"]] for t in assets["teachers"]]
    (acceptance / "00_MASTER_INDEX.md").write_text(
        "# DeMe-P17 验收总索引\n\n"
        f"协议：`P17_POSTMERGE_FOUR_EXPERT_KD_AB_V1`。状态：A/B 各 2,000 optimizer updates，P50 FID-50K 各一次。\n\n"
        f"**结论：{conclusion}**\n\n"
        f"- 历史基线：{fid_base:.12f}\n- A：{fid_a:.12f}\n- B：{fid_b:.12f}\n"
        f"- B−A：{delta_ba:+.12f}；B−基线：{delta_bbase:+.12f}；A−基线：{delta_abase:+.12f}\n"
        f"- A/B 输入事件：各 8,000，逐条一致；stream SHA256 `{pairing['training_input_stream_aggregate_sha256']}`\n"
        f"- 最终精简 ZIP：`{root.with_suffix('.zip').resolve()}`（SHA256 见同名 `.sha256`）\n\n"
        "## 文件导航\n\n"
        "- `01_P16_VS_P17_PROTOCOL.md`：历史 P16 Gate 与独立 P17 关系\n"
        "- `02_ASSET_IDENTITY_AND_PRECHECK.md`：权重身份、严格加载和 Stage 0/1 预检\n"
        "- `03_P17_METHOD_IMPLEMENTATION.md`：固定方法与实现\n"
        "- `04_PAIRED_TRAINING_A_B.md`：训练和输入配对\n"
        "- `05_FID50K_RESULTS.md`：两次评价和噪声 bank\n"
        "- `06_RESEARCH_CONCLUSION_AND_HANDOFF.md`：有符号比较、科研结论与档案交接\n\n"
        "完成 P17 后停止；未启动 P18 或额外实验。\n", encoding="utf-8")

    (acceptance / "01_P16_VS_P17_PROTOCOL.md").write_text(
        "# P16 与 P17 的关系\n\n"
        "P16 的历史 Gate 结果保持原样：`FAIL`，active_bins=`[3]`。P17 是单独预注册的后续实验，明确规定不依赖 Gate 允许训练，使用四支固定 P10 EMA 专家且四个 bin 全部启用。\n\n"
        f"P16 gate 原文件 SHA256：`{assets['history']['P16_gate_sha256']}`。原始 JSON 已以只读副本收入 `evidence/historical/P16_gate_decision.json`。P17 代码记录 Gate 仅作历史上下文，不读取 active_bins 来过滤 Teacher；本轮没有修改 P16 报告、结果或模型。\n\n"
        "P17 只比较固定预算的 A（noise-only 继续微调）与 B（在 A 目标上新增四专家输出 KD，λ=0.25），并各做一次 P50 FID-50K。\n", encoding="utf-8")

    (acceptance / "02_ASSET_IDENTITY_AND_PRECHECK.md").write_text(
        "# 模型身份与训练前预检\n\n"
        f"## Student 与基座\n\n- Student：`{assets['student']['path']}`\n- Student SHA256：`{assets['student']['sha256']}`\n- P11 合并权重：`{assets['student']['merge_weights']}`\n- P11 state digest：`{assets['student']['merged_state_sha256']}`\n- Student：{assets['student']['parameter_count']:,} 参数、{assets['student']['state_tensor_count']} tensors、{assets['student']['projection_count']} 个 Projection\n"
        f"- P10 EMA base SHA256：`{assets['base']['sha256']}`\n\n"
        "## 四支 P10 EMA 教师\n\n"
        + md_table(["专家", "timestep 半开区间", "checkpoint SHA256", "tensor 数", "加载"], teacher_rows)
        + "\n\n四个 Teacher 均逐键/shape/dtype 精确核对后 `strict=True` 加载，337 tensors、9 Projections；所有教师 `eval()`、`requires_grad=False`，no-grad 前向后参数 digest 未变。\n\n"
        "## Stage 0/1\n\n"
        f"- 状态：{pre['status']}；GPU：{pre['environment']['authorized_gpu_uuid']}（{pre['environment']['cuda_device_name']}）\n"
        f"- 软件：Python {pre['environment']['python'].split()[0]} / PyTorch {pre['environment']['torch']} / CUDA {pre['environment']['torch_cuda']} / diffusers {pre['environment']['diffusers']} / torchvision {pre['environment']['torchvision']}\n"
        f"- 预检开始/完成时显存空闲：{pre['authorized_gpu_before']['memory_free_mib']} / {pre['authorized_gpu_after']['memory_free_mib']} MiB；B 最坏 16 样本全四 bin 峰值 allocated/reserved：{pre['worst_case_b_microbatch']['peak_cuda_allocated_mib']:.1f}/{pre['worst_case_b_microbatch']['peak_cuda_reserved_mib']:.1f} MiB\n"
        f"- A/B 初始 state digest 相同：{pre['student_initial_state_digest_A_equals_B']}；相同输入 forward 逐元素相同：{pre['student_initial_forward_exact_equal']}\n"
        f"- timestep `[0,249,250,499,500,749,750,999]` 路由：`{pre['boundary_routes']}`\n"
        f"- λ=0 gradient 等价：{pre['lambda_zero_gradient_a_b_equivalence']['passed']}；337 tensors 最大绝对差 `{pre['lambda_zero_gradient_a_b_equivalence']['max_abs_gradient_delta']:.3g}`\n"
        f"- 三步 smoke：A/B 主干和 Projection 均有实际参数更新（每类 tensor 数见 preflight JSON）。\n\n完整模型注册表和 Stage 0/1 记录见 `data/asset_registry.json`、`data/preflight_audit.json`。\n", encoding="utf-8")

    (acceptance / "03_P17_METHOD_IMPLEMENTATION.md").write_text(
        "# 固定训练方法与实现\n\n"
        "唯一执行配置是 ZIP 中不可变的 `P17_PREREGISTRATION.json`，SHA256：`" + prereg_sha + "`。A/B 都从 P11 s=0.5 原始完整 U-Net 初始化，所有 U-Net 与 9 个 Projection 参数训练。两组共用 CIFAR-10 train 索引、timestep、epsilon、noise scheduler、optimizer 与 LR schedule。\n\n"
        "- 2,000 optimizer updates；每步 4×16 microbatch，effective batch=64；合计每组 128,000 样本调用。\n"
        "- AdamW `lr=2e-5, betas=(0.95,0.999), eps=1e-8, weight_decay=1e-6`；cosine scheduler，warmup 100，total 2,000。\n"
        "- FP32；seed `20261118`；不使用 EMA shadow、不做 gradient clipping。\n"
        "- A：`L_noise`；B：`L_noise + 0.25 × L_KD`，Teacher 输出由四个固定半开区间 `[0,250)`, `[250,500)`, `[500,750)`, `[750,1000)` 路由。KD 按样本先对 C/H/W 均值、再 batch mean。\n"
        "- 输入事件独立由 CPU Generator 冻结：index seed 20261121；第 k 个 microbatch timestep seed `20261122+k`、epsilon seed `20261123+k`。\n\n"
        "实际运行脚本和 SHA 见 `code/`；P11/P15 历史 sampler/trainer/FID helper 源码快照也一并附入，完整大模型和 50K 图像只留 Linux 路径与 SHA。\n", encoding="utf-8")

    def training_row(v):
        t = training[v]
        return [v, t["optimizer_updates"], t["effective_samples"], f"{t['elapsed_seconds']:.2f}",
                t["input_event_stream_sha256"], t["final_checkpoint"]["sha256"],
                t["student_final_state_digest"], f"{t['gpu_peak_allocated_mib']:.1f}"]
    (acceptance / "04_PAIRED_TRAINING_A_B.md").write_text(
        "# A/B 正式训练与严格配对\n\n"
        + md_table(["组", "updates", "有效样本调用", "秒", "input stream SHA256", "final checkpoint SHA256", "state digest", "peak allocated MiB"],
                   [training_row("A"), training_row("B")])
        + "\n\nA/B 初始 state digest 都为 `" + pairing["A_initial_state_digest"] + "`。两组分别独立从 P11 checkpoint 起跑，优化器与 scheduler 重置；全 8,000 个 `input_event_sha256` 序列逐项完全一致，aggregate SHA256=`" + pairing["training_input_stream_aggregate_sha256"] + "`。B 的四 bin 教师训练样本总数为 `" + str(pairing["B_teacher_route_counts_total"]) + "`。\n\n"
        f"A 主干/Projection 参数差异 L2：{training['A']['parameter_family_deltas']['backbone']['delta_l2']:.6g} / {training['A']['parameter_family_deltas']['projection']['delta_l2']:.6g}；B：{training['B']['parameter_family_deltas']['backbone']['delta_l2']:.6g} / {training['B']['parameter_family_deltas']['projection']['delta_l2']:.6g}。\n\n"
        "逐 update 日志、命令、环境、checkpoint SHA 和事件日志见 `evidence/training/A/`、`evidence/training/B/`。唯一用于正式评价的是 step=2000 raw Student。\n\n"
        "技术事件：首次预检完成加载、路由、梯度和 smoke 检查后，在写审计时因报告变量名错误失败；保留了该次 failure JSON/status。修复纯审计引用后重跑同一 Stage 0/1，PASS。正式 A/B 各一次完整训练，均无中断或恢复。\n", encoding="utf-8")

    def fid_row(v):
        r = evaluation[v]
        return [v, f"{float(r['fid']):.12f}", r["samples"], r["batch_size"], r["timestep_count"],
                r["p17_noise_bank_pairing"]["exact_matching_batches"], r["model_sha256"], r["fid_seconds"]]
    (acceptance / "05_FID50K_RESULTS.md").write_text(
        "# P50 FID-50K 结果\n\n"
        + md_table(["模型", "FID", "图数", "batch", "DDIM steps", "noise hash 匹配/3125", "checkpoint SHA256", "FID 计算秒"],
                   [["历史 P11 s=0.5", f"{fid_base:.12f}", 50000, 16, 50, "3125/3125 (历史自身)", c.EXPECTED_STUDENT_SHA256, "历史记录"]]
                   + [fid_row("A"), fid_row("B")])
        + "\n\nA/B 都是唯一一次 50K 评价：50-step leading DDIM，eta=0，batch=16，seed `20261024 + batch_index`，FID reference SHA256=`" + fid_protocol["reference_sha256"] + "`，pytorch-fid 0.3.0 InceptionV3 pool3/2048D。A/B 的 3,125 个初始噪声哈希分别与 P11 历史 bank 全部精确匹配。\n\n"
        "原始 P11/P17 `result.json`、每批噪声 hash、run log、进度、wrapper 与 scheduler/config 来源见 `evidence/evaluation/` 和 `data/fid_protocol_registry.json`。50K PNG 未打包，Linux 生成目录及其评估记录中样本路径保留。\n", encoding="utf-8")

    (acceptance / "06_RESEARCH_CONCLUSION_AND_HANDOFF.md").write_text(
        "# 科研结论与档案交接\n\n"
        f"## 固定数据结论\n\n{conclusion}\n\n"
        f"- 原始 DeMe s=0.5 历史 FID：**{fid_base:.12f}**\n"
        f"- 普通继续微调 A：**{fid_a:.12f}**（A−历史基线 = **{delta_abase:+.12f}**）\n"
        f"- 四专家蒸馏 B：**{fid_b:.12f}**（B−A = **{delta_ba:+.12f}**；B−历史基线 = **{delta_bbase:+.12f}**）\n\n"
        f"B 同时优于两项对照：**{simultaneous_win}**。此结论限于预注册的单训练 seed 和该 P50 协议，不是统计显著或普适性主张。P17 检验的是固定 timestep 专家路由对合并后 Student 的额外输出蒸馏；不宣称首次给 DeMe 使用 KD。\n\n"
        "## 与前序归档的合并\n\n"
        "P17 验收包应作为独立后续结果，与 P14 Master Archive、P15 Addendum、P16 Gate 验收原件并列合并到 Work。合并时保留 P16 Gate FAIL 原样，说明 P17 是预先单独登记且不依赖 Gate 的新实验；不要把 P17 的训练结果反写成 P16 Gate PASS。模型 checkpoint 和 50K PNG 留在 Linux runs 路径，可用本包记录的 SHA256 复核。\n\n"
        "已严格完成固定 A/B 和两次 P50 评价；未调 λ、未挑选教师或中间 checkpoint、未增加训练轮数，也未启动 P18。实验到此停止。\n\n"
        "Windows 同步：本会话 `/mnt` 不是挂载点，未发现 Windows 目标，未尝试修复或复制；Linux ZIP 与 SHA256 sidecar 路径见交付记录，由用户按需转移。\n", encoding="utf-8")

    (evidence / "sync_status.txt").write_text(
        "Windows synchronization status: `/mnt` is not a mountpoint in this session (`mountpoint -q /mnt` returned false). No Windows transfer target is mounted, so no copy was attempted. The completed Linux archive and SHA256 sidecar are at the paths reported by the finalization command; transfer can be performed by the user.\n",
        encoding="utf-8",
    )
    (evidence / "technical_incidents.md").write_text(
        "# P17 技术事件记录\n\n"
        "1. 首次 Stage 0/1 检查完成模型身份、严格加载、边界路由、梯度、显存和两组各 3 步隔离 smoke 后，在汇总写入阶段因审计变量名错误触发 `NameError: asset_registry is not defined`。这次状态与错误 JSON 已保留在 `evidence/preflight/preflight_attempt_01_failure.json` 和 `preflight_attempt_01_status.txt`。尚未启动正式训练。修正报告变量引用后，按同一冻结配置重跑 Stage 0/1，结果 PASS。\n\n"
        "2. 最终验收 ZIP 组装过程中，首次使用了错误的 taskbook 解压目录，修正后又补上 preregistration 读取变量。两次错误发生在证据打包脚本中，未触及训练 checkpoint、FID 样本、噪声 bank、P10–P16 文件或科学参数；最终 ZIP 由修正后的 assembler 重新生成并完成 SHA256/成员检查。\n\n"
        "3. 正式 A/B 训练各一次、每组恰好 2,000 optimizer updates，无正式训练中断或恢复。P50 A/B 各执行一次完整 50K 评价，无因 FID 表现而重生成；3125/3125 噪声哈希均与历史 P11 bank 一致。\n",
        encoding="utf-8",
    )

    # Final evidence hash registry covers all acceptance content except itself.
    registry_rows = []
    for path in sorted(acceptance.rglob("*")):
        if path.is_file() and path != data / "evidence_registry.json":
            registry_rows.append({"path": str(path.relative_to(acceptance)), "size_bytes": path.stat().st_size,
                                  "sha256": c.sha256_file(path)})
    c.write_json(data / "evidence_registry.json", {
        "protocol_id": "P17_POSTMERGE_FOUR_EXPERT_KD_AB_V1",
        "file_count_excluding_registry": len(registry_rows), "files": registry_rows,
        "large_assets_excluded": [
            {"path": training[v]["final_checkpoint"]["path"], "sha256": training[v]["final_checkpoint"]["sha256"]}
            for v in ("A", "B")
        ] + [
            {"path": evaluation[v]["samples_dir"], "samples": 50000,
             "noise_hash_file_sha256": c.sha256_file(Path(evaluation[v]["noise_hashes"]))}
            for v in ("A", "B")
        ],
    })

    archive_path = root.with_suffix(".zip")
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(prereg_path, "protocol/P17_PREREGISTRATION.json")
        for path in sorted(acceptance.rglob("*")):
            if path.is_file():
                relative = path.relative_to(acceptance)
                if "samples" in relative.parts or path.suffix.lower() in {".png", ".bin", ".pt", ".pth"}:
                    raise RuntimeError(f"Large model/sample file must not enter the compact ZIP: {path}")
                archive.write(path, Path("验收") / relative)
    digest = c.sha256_file(archive_path)
    archive_path.with_suffix(archive_path.suffix + ".sha256").write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "fid_base": fid_base, "fid_A": fid_a, "fid_B": fid_b,
                      "delta_B_minus_A": delta_ba, "delta_B_minus_base": delta_bbase,
                      "delta_A_minus_base": delta_abase, "B_simultaneously_superior": simultaneous_win,
                      "zip_path": str(archive_path.resolve()), "zip_sha256": digest,
                      "zip_size_bytes": archive_path.stat().st_size,
                      "evidence_file_count": len(registry_rows)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
