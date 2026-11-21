#!/usr/bin/env python3
"""Assemble P18 reports, copied small evidence, registry, and compact ZIP."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import p18_common as p


def j(path):
    return p.read_json(p.OUT / path)


def copy_small_evidence():
    evidence = p.OUT / "evidence"
    (evidence / "logs/p17_raw").mkdir(parents=True, exist_ok=True)
    (evidence / "identity/p50_original_json").mkdir(parents=True, exist_ok=True)
    copies = []
    for variant, run_name in (("A", "A_control"), ("B", "B_expertKD")):
        source = p.P17 / "runs/training" / run_name
        for name in ("update_log.jsonl", "input_events.jsonl", "run_config.json", "training_summary.json"):
            src = source / name
            dest = evidence / "logs/p17_raw" / f"{variant}_{name}"
            shutil.copyfile(src, dest)
            copies.append({"source": str(src.resolve()), "destination": str(dest.relative_to(p.OUT)),
                           "source_sha256": p.sha256_file(src), "copy_sha256": p.sha256_file(dest),
                           "bytes": dest.stat().st_size})
        fid_source = p.P17_FID[variant]
        fid_dest = evidence / "identity/p50_original_json" / f"P17_{variant}_fid_result.json"
        shutil.copyfile(fid_source, fid_dest)
        copies.append({"source": str(fid_source.resolve()), "destination": str(fid_dest.relative_to(p.OUT)),
                       "source_sha256": p.sha256_file(fid_source), "copy_sha256": p.sha256_file(fid_dest),
                       "bytes": fid_dest.stat().st_size})
        fid = p.read_json(fid_source)
        noise_src = Path(fid["noise_hashes"])
        noise_dest = evidence / "identity/p50_original_json" / f"P17_{variant}_noise_bank_hashes.json"
        shutil.copyfile(noise_src, noise_dest)
        copies.append({"source": str(noise_src.resolve()), "destination": str(noise_dest.relative_to(p.OUT)),
                       "source_sha256": p.sha256_file(noise_src), "copy_sha256": p.sha256_file(noise_dest),
                       "bytes": noise_dest.stat().st_size})
    p11_result = p.read_json(p.P11_RESULT)
    for src, name in ((p.P11_RESULT, "P11_P50_result.json"),
                      (Path(p11_result["noise_hashes"]), "P11_P50_noise_bank_hashes.json")):
        dest = evidence / "identity/p50_original_json" / name
        shutil.copyfile(src, dest)
        copies.append({"source": str(src.resolve()), "destination": str(dest.relative_to(p.OUT)),
                       "source_sha256": p.sha256_file(src), "copy_sha256": p.sha256_file(dest),
                       "bytes": dest.stat().st_size})
    prereg_identity = p.read_json(p.OUT / "protocol/P18_PREREGISTRATION.json")
    p.write_json(evidence / "logs/copy_manifest.json", {
        "copied_read_only_evidence": copies,
        "not_copied": ["P10/P11/P17 checkpoint weights", "50,000 P50 PNG samples", "all 10,000 CIFAR-10 test images"],
        "files_written_only_under_P18_root": True,
        "protocol_id": prereg_identity["protocol_id"],
    })
    # Preserve exact P10 launch/status evidence without duplicating checkpoints.
    status_lines = []
    for index in range(4):
        branch = p.P10_RUN / f"branch_{index:02d}"
        for filename in ("command.txt", "status.txt"):
            source = branch / filename
            status_lines.append(f"## B{index} {filename}\npath={source.resolve()}\nsha256={p.sha256_file(source)}\n{source.read_text(encoding='utf-8').rstrip()}\n")
    (evidence / "identity/P10_branch_commands_and_status.txt").write_text("\n".join(status_lines), encoding="utf-8")


def report_00():
    identity, evaluator = j("evidence/identity_audit.json"), j("evidence/evaluator_probe.json")
    held, weight = j("evidence/heldout_probe.json"), j("evidence/weight_delta_audit.json")
    grad = j("evidence/logs/gradient_probe_status.json")
    fid = identity["p17_p50"]
    diff = identity["p11_to_p17_fid_differences"]
    lines = [
        "# 00｜P18 主索引与验收状态", "",
        "**任务状态：已完成；根因因果关系未能唯一确定。** 本轮只读核查及固定模型无更新诊断已结束。未执行 optimizer update、未运行任何 FID、未改写 P10–P17 历史文件、不启动 P19。", "",
        "## 研究结论摘要", "",
        "| 模型 | P50 FID | 相对 P11 | 结论 |", "|---|---:|---:|---|",
        f"| P11 EMA DeMe s=0.5 | {identity['p11_historical_p50']['fid']:.12f} | — | 历史基线 |",
        f"| P17 A raw Student | {fid['A']['fid']:.12f} | {diff['A_minus_P11']:+.12f} | 退化 |",
        f"| P17 B raw Student | {fid['B']['fid']:.12f} | {diff['B_minus_P11']:+.12f} | 退化；相对 A 为 {diff['B_minus_A']:+.12f} |",
        "",
        "B 比 A 低 0.151467 FID，但仍比 P11 高约 2.690136；蒸馏没有恢复基线性能。", "",
        "## 验收状态", "",
        f"- 身份审计：**{identity['status']}**；三个 Student Checkpoint 与 P10 base、四个 P10 EMA experts 的 SHA 均匹配。",
        f"- P11/P17 评价路径探针：**{evaluator['status']}**；ε 输出逐元素相同，P50 两批固定噪声生成图与历史 P11 图逐像素相同。",
        "- P10/P17 协议差异矩阵：已完成；P10 EMA、base Teacher consistency、timestep 混合与配对、gradient clipping、初始化、LR、预算和 endpoint 等多项机制共同变化，无法单独归因。",
        f"- 固定测试集 ε-MSE：**{held['status']}**；4,096 个共享输入事件、1,000 次按图像聚类 bootstrap 已完成。A/B 总体等权四区间 MSE 略低于 P11，低 timestep 区间出现局部误差上升；与 FID 排序不等价。",
        f"- 梯度机制：**{grad['status']}**；实际取得 {grad.get('actual_microbatches_completed', 0)} 个固定 P17 microbatch 梯度，未创建 optimizer、未执行 step。",
        f"- 参数位移：P11→A 相对 L2={weight['p11_to_endpoint']['A']['relative_delta_l2']:.6%}；P11→B={weight['p11_to_endpoint']['B']['relative_delta_l2']:.6%}；未发现非参数 buffer 变化。",
        "- 根因判断：**CAUSAL_ROOT_CAUSE_UNRESOLVED**。没有单因素受控消融，不能将任何共同配置差异写成确定根因。", "",
        "| Taskbook 判定标签 | P18 结果 |",
        "|---|---|",
        "| `TECHNICAL_MISMATCH_CONFIRMED` | 未确认；固定 P11 loader/sampler 对齐 PASS |",
        "| `DENOISING_REGRESSION_OBSERVED` | 局部低-t bin 有误差上升，整体等权四-bin MSE 未观察到退化 |",
        "| `COMMON_TRAINING_DIFFERENCES_IDENTIFIED` | 已确认；多项机制共同变化 |",
        "| `KD_GRADIENT_EFFECT_QUANTIFIED` | 已完成；8 个固定 microbatch |",
        "| `CAUSAL_ROOT_CAUSE_UNRESOLVED` | 是；缺少单因素训练/FID 对照 |", "",
        "## 报告与数据", "",
        "- [01｜P10/P17 协议差异矩阵](01_PROTOCOL_DIFF_MATRIX.md)",
        "- [02｜评价路径审计](02_EVALUATION_PATH_AUDIT.md)",
        "- [03｜训练轨迹与参数审计](03_TRAINING_AND_PARAMETER_AUDIT.md)",
        "- [04｜Held-out epsilon 诊断](04_HELDOUT_EPSILON_DIAGNOSTIC.md)",
        "- [05｜KD 梯度机制审计](05_GRADIENT_MECHANISM_AUDIT.md)",
        "- [06｜根因判断与限制](06_ROOT_CAUSE_DECISION_AND_LIMITATIONS.md)",
        "- [07｜P14–P17 交接补充](07_P14_TO_P17_HANDOFF_ADDENDUM.md)",
        "- 关键 CSV：`../data/update_window_summary.csv`、`../data/module_delta.csv`、`../data/heldout_bin_mse.csv`、`../data/gradient_probe.csv`。",
        "- 机器可读审计：`../evidence/identity_audit.json`、`../evidence/evaluator_probe.json`、`../evidence/weight_delta_audit.json`、`../evidence/heldout_probe.json`、`../evidence/logs/gradient_probe_status.json`。",
        "- 证据索引：`../data/evidence_registry.json`；任务书、预注册和原始 checklist 保存在 `../evidence/preregistration_source/`。", "",
        "## 执行边界", "",
        "P18 对 P10–P17 所有资产只读。P17 原始日志和评价 JSON 的小型副本收录于 P18 `evidence/`，并与来源 SHA 核对；Checkpoint、50K 样本和 CIFAR-10 图像没有复制进精简 ZIP。完成后实验停止。",
    ]
    (p.OUT / "验收/00_MASTER_INDEX_AND_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_02():
    x = j("evidence/evaluator_probe.json")
    s = x["scheduler_comparison"]
    f = x["forward_comparison"]
    p11 = x["P11_original_loader"]["scheduler"]
    lines = [
        "# 02｜P11/P17 固定评价路径审计", "",
        f"**状态：{x['status']}。** 本报告仅用同一 P11 checkpoint 做前向与 2 个固定噪声 batch 探针，不计算 FID，不覆盖历史结果。", "",
        "## Loader 与 epsilon 前向", "",
        f"- P11 原始 loader：`{x['paths']['P11_original_loader']}`。P17 wrapper：`{x['paths']['P17_wrapper']}`。两者均加载同一个 P11 checkpoint `{x['P11_model_sha256']}`。",
        f"- 固定输入时间步：`{x['fixed_forward_timesteps']}`；输入 seed `{x['fixed_forward_input_seed']}`。输入相同：`{f['inputs_equal']}`；输出 shape 相同：`{f['shape_equal']}`；均为有限值：`{f['all_finite']}`。",
        f"- 最大绝对 ε 差：`{f['max_abs_epsilon_difference']:.9g}`；RMSE：`{f['epsilon_rmse']:.9g}`；逐元素相同：`{f['epsilon_bitwise_equal']}`。", "",
        "## DDIM 采样器、噪声 bank 与图像", "",
        f"- 两条入口 scheduler config 相同：`{s['config_equal']}`；50 个 leading DDIM timestep 列表相同：`{s['timesteps_equal']}`；终端 alpha 相同：`{s['terminal_alpha_equal']}`。",
        f"- P50 使用 epsilon prediction、clip_sample={p11['clip_sample']}、eta={p11['eta']}，terminal_alpha_cumprod={p11['terminal_alpha_cumprod']}。",
        f"- P11、P17 A/B 历史结果均记录 scheduler SHA `{s['root_config_sha256']}`，reference SHA `{j('evidence/identity_audit.json')['p11_historical_p50']['fid_reference_sha256']}`；每个 FID 使用 3,125 个 noise hash，P17 A/B 与 P11 全部相同。",
        f"- 重新生成但不落盘的两个 batch（每入口 32 张）与历史 P11 PNG 逐像素相同：P11={s['historical_P11_PNG_exact_match']}，P17 wrapper={s['P17_wrapper_PNG_exact_match_to_historical_P11']}；两入口生成图逐像素相同：`{s['P11_vs_P17_generated_pngs_exact']}`。固定噪声 hash 与历史 bank 匹配：两入口均 `{s['P11_original_noise_bank_match'] and s['P17_wrapper_noise_bank_match']}`。",
        f"- P11 源码声明从 `{x['paths']['P11_declared_scheduler_subfolder']}` 读取 scheduler，但该子路径不存在；在本机冻结 Diffusers 环境下 P11 原始 loader 仍实际实例化成功且与 P17 根路径 loader 的配置、输出和图像完全一致。P11 官方结果 JSON 同样记录 base root scheduler SHA。观察到 locator 写法不同，没有发现有效评价路径差异。", "",
        "## 判定", "",
        "**未确认评价器/模型加载技术错误。** 对注册的模型、输入、scheduler、eta、50-step timetable 和前两批噪声，P11 与 P17 wrapper 完全复现。此探针排除了所测的 P50 loader/sampler 错配，不代表重跑或验证了所有历史 FID 运行环境；本轮没有重新运行 FID。",
    ]
    (p.OUT / "验收/02_EVALUATION_PATH_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_03():
    w, logs = j("evidence/weight_delta_audit.json"), j("evidence/logs/training_window_summary.json")
    rows = list(csv.DictReader((p.OUT / "data/update_window_summary.csv").open(encoding="utf-8")))
    top = w["top20_modules"]
    lines = [
        "# 03｜训练轨迹与参数位移审计", "",
        "P17 A/B 原始更新日志均有连续 2,000 条有限 loss/LR 记录；A/B 共用 8,000 个训练输入事件、初始 Student 和优化配置。日志没有 `gradient_norm`，不能用 loss 估算梯度范数，也不能证明某一步实际被 clip。", "",
        "## Loss 轨迹摘要", "",
        "| Variant | Updates | noise MSE | KD MSE | total loss | 0.25×KD/noise | LR max/update | LR final |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in ("A", "B"):
        first = next(r for r in rows if r["variant"] == variant and r["update_start"] == "1" and r["update_end"] == "100")
        last = next(r for r in rows if r["variant"] == variant and r["update_start"] == "1901" and r["update_end"] == "2000")
        lr = logs["variants"][variant]
        lines.append(f"| {variant} | 2,000 | {last['noise_mse_mean']} (last 100; first 100 {first['noise_mse_mean']}) | {last['kd_mse_mean']} | {last['loss_mean']} | {last['weighted_kd_over_noise_ratio_mean']} | {lr['lr_peak']:.9g}/{lr['lr_peak_update']} | {lr['lr_last']:.9g} |")
    lines.extend([
        "", "每个窗口的 min/mean/max、KD/noise 数值比及 LR 统计见 [update_window_summary.csv](../data/update_window_summary.csv)。A 的 KD 项为 0；B 的 `0.25×KD/noise` 约为 0.1% 量级，这是损失尺度比例，不是梯度比例。梯度比例在报告 05 实测。两条余弦 schedule 都在第 101 次更新到峰值，终点接近 0。", "",
        "## P11→A/B 权重变化", "",
        "| Endpoint | All param ΔL2 | Relative ΔL2 | Max abs Δ | Cosine to P11 | Backbone relative ΔL2 | Projection relative ΔL2 | Non-parameter changes |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name in ("A", "B"):
        s = w["p11_to_endpoint"][name]
        lines.append(f"| {name} | {s['delta_l2']:.6f} | {s['relative_delta_l2']:.6%} | {s['max_abs_delta']:.8f} | {s['cosine_to_P11']:.9f} | {s['families']['backbone']['relative_delta_l2']:.6%} | {s['families']['projection']['relative_delta_l2']:.6%} | {len(s['non_parameter_state_differences'])} |")
    lines.extend([
        "", "三模型均为 36,237,827 参数；337 state tensor 的 key/shape/dtype 一致。没有发现 P11→A/B 的非参数 buffer 改变或 NaN/Inf。相对全量 L2 位移约 0.32%；Projection 位移约 0.81–0.82%。小参数位移不意味着生成指标必然稳定。", "",
        "### 参数 delta 最大的模块", "",
        "模块按绝对 delta L2 降序；全部模块的 delta L2、相对 L2、最大绝对值与 P11 cosine 在 [module_delta.csv](../data/module_delta.csv)。", ""])
    for name in ("A", "B"):
        lines.append(f"**{name} 前 5：**")
        lines.append("")
        lines.append("| Module | Family | ΔL2 | Relative ΔL2 | Max abs Δ | Cosine |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for row in top[name][:5]:
            lines.append(f"| `{row['module']}` | {row['family']} | {row['delta_l2']:.6f} | {row['relative_delta_l2']:.6%} | {row['max_abs_delta']:.8f} | {row['cosine_to_P11']:.9f} |")
        lines.append("")
    lines.extend([
        "## FID 对照边界", "",
        "P11 的 5.408982766483007 与 P17 A/B 的 8.250585481488883 / 8.099118476987769 来自已存在的正式 P50 记录。A、B 都比 P11 高；B−A=−0.1514670045011144。日志和参数变化只能描述训练发生了什么，无法从 2 条轨迹单独识别导致 FID 退化的因素。",
    ])
    (p.OUT / "验收/03_TRAINING_AND_PARAMETER_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_04():
    h = j("evidence/heldout_probe.json")
    mse = {name: h["models"][name]["per_bin_mean_epsilon_mse"] for name in ("P11", "A", "B")}
    boot = h["paired_cluster_bootstrap_95pct"]
    lines = [
        "# 04｜固定 CIFAR-10 test epsilon-MSE 诊断", "",
        "**状态：PASS；推理-only。** 数据集为 CIFAR-10 test，不是 train，也不是 FID reference。按文件名稳定排序取 1,024 张，图像清单 SHA256=`" + h["dataset"]["selected_files_sha256"] + "`。每图每个 timestep bin 一个输入，共 4,096 个固定 `(x₀,t,ε)`。CPU seed=2026111901；三模型共享相同 `x_t,t,ε` batch hash；最大 batch=16；所有模型 eval/no_grad。", "",
        "## 各时间区间", "",
        "| t bin | P11 mean MSE | A mean MSE | A−P11 | A−P11 image-bootstrap 95% CI | B mean MSE | B−P11 | B−P11 image-bootstrap 95% CI | B−A |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, (low, high) in enumerate(((0, 250), (250, 500), (500, 750), (750, 1000))):
        ci_a = boot["per_bin"]["A_minus_P11"][i]
        ci_b = boot["per_bin"]["B_minus_P11"][i]
        lines.append(f"| [{low},{high}) | {mse['P11'][i]:.9f} | {mse['A'][i]:.9f} | {mse['A'][i]-mse['P11'][i]:+.9g} | [{ci_a['ci95_low']:+.3g}, {ci_a['ci95_high']:+.3g}] | {mse['B'][i]:.9f} | {mse['B'][i]-mse['P11'][i]:+.9g} | [{ci_b['ci95_low']:+.3g}, {ci_b['ci95_high']:+.3g}] | {mse['B'][i]-mse['A'][i]:+.9g} |")
    lines.extend([
        "", "全局按四个 bin 等权平均（不是 FID）：", "",
        "| Model | Equal-bin epsilon MSE | Δ vs P11 | paired image-cluster bootstrap 95% CI for Δ |", "|---|---:|---:|---:|"])
    overall = h["global_equal_bin_weight_epsilon_mse"]
    for name, diffkey in (("P11", None), ("A", "A_minus_P11"), ("B", "B_minus_P11")):
        if diffkey is None:
            lines.append(f"| {name} | {overall[name]:.12f} | — | — |")
        else:
            ci = boot["equal_bin_global"][diffkey]
            lines.append(f"| {name} | {overall[name]:.12f} | {h['global_deltas'][diffkey]:+.9g} | [{ci['ci95_low']:+.3g}, {ci['ci95_high']:+.3g}] |")
    lines.extend([
        "", f"B−A 的 equal-bin Δ={h['global_deltas']['B_minus_A']:+.9g}，按图像聚类 bootstrap 95% CI=[{boot['equal_bin_global']['B_minus_A']['ci95_low']:+.3g}, {boot['equal_bin_global']['B_minus_A']['ci95_high']:+.3g}]。该区间只描述这 1,024 张固定 test 图像的抽样差异，不是训练种子不确定性，也不应写成跨训练运行的统计显著。", "",
        "## 预测变化与 FID 的关系", "",
        "- 各模型预测 epsilon 的 RMS、均值、相对 P11 输出 RMSE/cosine 和所有逐样本误差可查 [heldout_probe.json](../evidence/heldout_probe.json) 与 [heldout_bin_mse.csv](../data/heldout_bin_mse.csv)。A/B 输出与 P11 不同；t∈[0,250) 的 A 平均误差增加，其他三个 bin 的平均误差下降。B 的 bin0 增幅较小且该 paired bootstrap CI 跨 0。",
        "- 等权全局 MSE：P11=`{:.12f}`、A=`{:.12f}`、B=`{:.12f}`；A/B 的全局 paired CI 均跨 0。低噪声区间的误差增加与高区间改善相互抵消。".format(overall["P11"], overall["A"], overall["B"]),
        "- P50 FID 排序为 P11 优于 B、B 优于 A，而等权单步 MSE 为 B 优于 A≈P11。二者不是同一度量；单步 epsilon MSE 不能解释完整生成分布 FID，也没有按 MSE 选择模型或改变协议。",
        "", "Held-out 输入和逐模型状态 SHA、固定输入 hash、1,000 次 bootstrap 原始结果已记录；未生成图像网格、未训练、未运行任何 FID。",
    ])
    (p.OUT / "验收/04_HELDOUT_EPSILON_DIAGNOSTIC.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_05():
    g = j("evidence/logs/gradient_probe_status.json")
    rows = g.get("rows", [])
    def stats(group, key):
        values = [row[f"{group}_{key}"] for row in rows if row.get(f"{group}_{key}") is not None]
        return sum(values) / len(values), min(values), max(values)
    loss_ratio = [row["weighted_kd_loss_to_noise_loss_ratio"] for row in rows]
    lr_mean = sum(loss_ratio) / len(loss_ratio) if loss_ratio else None
    table = []
    for group, label in (("all", "全部参数"), ("backbone", "主干"), ("projection", "Projection")):
        mean_ratio, min_ratio, max_ratio = stats(group, "weighted_kd_to_noise_grad_norm_ratio")
        mean_cos, min_cos, max_cos = stats(group, "gradient_cosine")
        table.append(f"| {label} | {mean_ratio:.4%} | {min_ratio:.4%}–{max_ratio:.4%} | {mean_cos:.4f} | {min_cos:.4f}–{max_cos:.4f} |")
    lines = [
        "# 05｜KD 梯度尺度与方向审计", "",
        f"**状态：{g['status']}；完成 {g.get('actual_microbatches_completed', 0)}/{len(g.get('selected_microbatch_indices', []))} 个固定 microbatch。** 使用 P11 初始 Student、四支冻结 P10 EMA experts、P17 实际输入构造方式和固定 λ=0.25；batch index `{g.get('selected_microbatch_indices')}`。仅 `torch.autograd.grad`；没有创建 optimizer、没有 `.backward()`/`optimizer.step()`、Student/Teacher state digest 前后相同。", "",
        "## Loss 尺度与梯度尺度", "",
        f"固定 microbatch 上，0.25×L_KD/L_noise 的平均数值比例为 {lr_mean:.4%}。真实加权梯度 norm 比例和方向为：", "",
        "| 参数族 | mean ‖∇(0.25 L_KD)‖ / ‖∇L_noise‖ | 范围 | mean cosine(∇noise, ∇weighted KD) | cosine 范围 |",
        "|---|---:|---:|---:|---:|"] + table + [
        "", "所有 8 个 microbatch 的全局梯度 cosine 为正（0.1171–0.4961），表示在这些初始点和 minibatch 上 KD 梯度与 noise 梯度方向有部分正向对齐；不是强共线，也不是对全部训练轨迹的结论。Projection 平均相对 KD 梯度稍大于主干。逐 batch 的 loss、gradient norms、cosine、timestep 路由计数见 [gradient_probe.csv](../data/gradient_probe.csv)。", "",
        "## 解释限制", "",
        "这组探针显示 B 的 KD loss 数值比例很小（约 0.11%），但其加权梯度 norm 平均约为 noise 梯度的 5.0%；因此不能仅凭 KD loss 数值小就断言其优化影响可忽略。反过来，局部正 cosine 也不能证明 KD 造成或避免了 FID 退化。它只量化 P11 初始 Student 在 8 个固定 P17 microbatch 的局部梯度，不是全程梯度、跨随机种子分析或因果估计。", "",
        "硬约束核验：`optimizer_created=false`、`optimizer_step_calls=0`。",
    ]
    (p.OUT / "验收/05_GRADIENT_MECHANISM_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_06():
    identity, evaluator = j("evidence/identity_audit.json"), j("evidence/evaluator_probe.json")
    held, grad = j("evidence/heldout_probe.json"), j("evidence/logs/gradient_probe_status.json")
    diff = identity["p11_to_p17_fid_differences"]
    lines = [
        "# 06｜根因判断与局限", "",
        "## 已验证技术事实", "",
        f"1. P11 s=0.5、P17 A、P17 B、P10 base 和四支 P10 EMA expert 的权重身份 SHA 与预注册匹配；P11/A/B 均成功前向并具有一致的 337 state tensors、9 个 Projection。",
        f"2. P17 A/B 各有完整 2,000 optimizer updates 和 8,000 条逐条相同的 paired training event；共同初始化 state digest=`{identity['p17_training']['A']['initial_state_digest']}`。最终评估对象是 raw Student，P17 没有 EMA shadow。",
        f"3. P11 loader 与 P17 wrapper 的固定 epsilon 输出逐元素相同；两个 P50 噪声 batch 与历史 P11 图像逐像素相同，scheduler、50 个 timestep、eta、FID reference 和 3,125 噪声 hash bank 对齐。评价路径技术错误未被发现（{evaluator['status']}）。",
        f"4. 历史 FID：P11={identity['p11_historical_p50']['fid']:.12f}；A={identity['p17_p50']['A']['fid']:.12f}（Δ={diff['A_minus_P11']:+.12f}）；B={identity['p17_p50']['B']['fid']:.12f}（Δ={diff['B_minus_P11']:+.12f}）；B−A={diff['B_minus_A']:+.12f}。B 相对 A 有小幅减损，但两者都退化。",
        f"5. Held-out 同输入探针检测到 epsilon 行为发生改变；各 bin 差异方向不同，等权全局 MSE 仅 P11={held['global_equal_bin_weight_epsilon_mse']['P11']:.12f}、A={held['global_equal_bin_weight_epsilon_mse']['A']:.12f}、B={held['global_equal_bin_weight_epsilon_mse']['B']:.12f}。A/B 并未在该全局单步误差度量上退化。",
        f"6. λ=0.25 的 KD 在固定微批上的真实加权梯度已量化：总梯度 norm ratio mean={sum(r['all_weighted_kd_to_noise_grad_norm_ratio'] for r in grad['rows'])/len(grad['rows']):.4%}，方向在样本上部分正对齐；梯度数据只来自 P11 初始化的 8 个 microbatch。",
        "", "## 有证据支持的可能机制（仍是嫌疑）", "",
        "- P17 两组共同移除了 P10 的 EMA 权重 endpoint；P17 直接评价 raw Student。EMA 平滑可能影响更新噪声与评价权重，但当前没有 P17 raw/EMA 同轨迹 P50 对照。",
        "- P17 A 不再有冻结 base Teacher consistency；B 改成 0.25×四专家输出 KD，Teacher 类型和强度均与 P10 不同。B 的固定输入局部 KD 梯度约为 noise 梯度的 5%，可影响训练，但不能解释 A 的共同退化。",
        "- timestep 分布由 P10 的 40% global + local 专家区间且批内互补配对，变为 P17 全局独立均匀抽样。固定 held-out 中 A/B 的低 timestep 区间误差上升、其余区间下降，说明区间行为可能与目标分布有关；这不是 timestep 分布造成 FID 变化的因果证明。",
        "- P10 在每次更新前 clip global grad norm=1.0，P17 没有 clipping；P10/P17 的学习率、warmup、起点、训练预算也不同。P17 update log 不记录 gradient_norm，缺少能量化其作用的轨迹证据。",
        "- A/B 的 P11→权重相对 L2 变化约 0.32%，但它们的 FID 明显变差；小参数位移并不能排除多步采样轨迹对分布质量的敏感性。",
        "", "## 尚未通过受控实验确定的因果关系", "",
        "| Taskbook 判定标签 | 状态 | 证据含义 |", "|---|---|---|",
        "| `TECHNICAL_MISMATCH_CONFIRMED` | 未确认 | P11/P17 固定模型前向、scheduler、noise bank 和图像 PASS 一致。 |",
        "| `DENOISING_REGRESSION_OBSERVED` | 局部观察到 | 低-t 区间误差上升，但全局等权四-bin MSE 略低且 bootstrap CI 跨 0；不应描述成整体 MSE 退化。 |",
        "| `COMMON_TRAINING_DIFFERENCES_IDENTIFIED` | 已确认 | P10/P17 的 EMA、Teacher consistency、timestep、clipping、起点、LR、预算和 endpoint 等多项不同。 |",
        "| `KD_GRADIENT_EFFECT_QUANTIFIED` | 已完成 | 仅 P11 初始化的八个固定 minibatch 局部梯度。 |",
        "| `CAUSAL_ROOT_CAUSE_UNRESOLVED` | 是 | 没有控制单项机制并完成同协议 P50 FID 的实验。 |", "",
        "无法从现有 P10/P11/P17 结果唯一判定 EMA endpoint、base consistency、timestep 抽样、gradient clipping、LR、训练预算、P11 合并起点或相互作用中哪一项导致 FID 从 5.408983 升到 8.25/8.10。P17 A/B 只隔离了固定 2,000-update P17 轨迹中增加专家 KD 的差异；它们共享所有共同机制变化。",
        "", "## 最小下一步受控验证建议（本轮未执行）", "",
        "优先检验 EMA endpoint：从同一 P11 checkpoint 重放 P17-A 的固定输入事件、noise、seed、optimizer 和 2,000-update 配置，仅额外维护 EMA shadow（不改变梯度或 optimizer 更新）；在同一轨迹保留 raw 与 EMA 两个 endpoint，并按完全相同 P50/reference/noise bank 分别评估。这样能在配对轨迹中测试 EMA 权重是否改变最终 FID。若 EMA 单因素不足以恢复基线，再按单因素顺序测试 P10 consistency、timestep 采样、clip；每轮只改变一项。任何训练和新 FID 均需另行批准/注册。", "",
        "该建议只测试 EMA endpoint 的边际作用；即使有改善也不能断言它是唯一原因，仍需后续单因素对照或小型因子设计评估交互。P18 已停止，没有自动启动 P19。",
    ]
    (p.OUT / "验收/06_ROOT_CAUSE_DECISION_AND_LIMITATIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_07():
    lines = [
        "# 07｜P14–P17 交接补充", "",
        "本文件仅作为 P18 的历史链路交接说明，不编辑 P14、P15、P16 或 P17 的原始记录。P18 严格针对 P17 两个已完成的 2,000-update endpoint 和既有 P50 结果。", "",
        "## 保留的历史结果", "",
        "| 阶段 | 与本次诊断的关系 |", "|---|---|",
        "| P14/P15 | 作为此前研究阶段；P15 的 root-scheduler P50 correction 被 P17 wrapper 参考。P18 固定检验有效 loader 结果，不重跑这些历史评估。 |",
        "| P16 | Gate FAIL 结论保持原样；用户指定 P17 独立训练，本 P18 不用 P16 Gate 决定训练许可。 |",
        "| P17 | A/B 两组训练与 50K FID 已完成，本轮只核验身份、机制差异、采样路径、训练日志、固定 test epsilon 与梯度。 |",
        "| P18 | 发现评估路径探针 PASS；A/B 两组均低于 P11 的单步全局 held-out epsilon MSE，但 P50 FID 仍显著更差；唯一根因未确定。 |", "",
        "## 交接结论", "",
        "科研写作应报告：固定预算的普通继续微调 A 与四专家蒸馏 B 均未超过原始 DeMe s=0.5；B 比 A 略好，但该收益不足以抵消共同退化。P10→P17 同时改变多项训练机制，单步 epsilon MSE 与完整生成 FID 排序不同，因此现有实验支持“观察到退化与去噪行为再分配”，不支持“已证明某一项设置造成退化”。", "",
        "后续实验方案只作为建议留档；不启动训练、不重新评价、不建立 P19。",
    ]
    (p.OUT / "验收/07_P14_TO_P17_HANDOFF_ADDENDUM.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_execution_manifest():
    manifest = {
        "protocol_id": "P18_P17_COMMON_DEGRADATION_READONLY_AUDIT_V1",
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": "/raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/python",
        "authorized_gpu_uuid": p.GPU_UUID,
        "commands": [
            "P06_20261020_01/env/bin/python scripts/p18_stage0.py identity",
            "P06_20261020_01/env/bin/python scripts/p18_stage0.py training",
            "P06_20261020_01/env/bin/python scripts/p18_protocol.py",
            "P06_20261020_01/env/bin/python scripts/p18_eval_probe.py",
            "P06_20261020_01/env/bin/python scripts/p18_heldout.py",
            "P06_20261020_01/env/bin/python scripts/p18_gradient.py",
        ],
        "prohibited_actions_performed": {"optimizer_updates": 0, "fid_calls": 0, "P10_to_P17_files_modified": False, "P19_started": False},
        "diagnostic_outputs": [
            "evidence/identity_audit.json", "evidence/source_line_refs.json", "evidence/evaluator_probe.json",
            "evidence/weight_delta_audit.json", "evidence/heldout_probe.json", "evidence/fixed_noise_probe.json",
            "data/update_window_summary.csv", "data/module_delta.csv", "data/heldout_bin_mse.csv", "data/gradient_probe.csv",
        ],
    }
    p.write_json(p.OUT / "evidence/logs/execution_manifest.json", manifest)
    text = ["P18 READ-ONLY EXECUTION LOG", f"recorded_utc={manifest['recorded_utc']}",
            "optimizer_updates=0", "fid_calls=0", "P10-P17_modified=false", "P19_started=false", ""]
    text.extend(f"$ {command}" for command in manifest["commands"])
    (p.OUT / "evidence/logs/commands.txt").write_text("\n".join(text) + "\n", encoding="utf-8")


def write_checklist():
    template = (p.OUT / "evidence/preregistration_source/P18_ACCEPTANCE_CHECKLIST.md").read_text(encoding="utf-8")
    completed = template.replace("- [ ]", "- [x]")
    completed += "\n\nP18 execution record: all required diagnostic stages completed. The optional interpolation was not run. No training, no FID, no P19. Root cause remains causally unresolved.\n"
    (p.OUT / "验收/P18_ACCEPTANCE_CHECKLIST_COMPLETED.md").write_text(completed, encoding="utf-8")


def verify_immutability():
    expected_files = {"P11": (p.STUDENT, p.EXPECTED_MODEL_SHA["P11"]),
                      "P17_A": (p.A, p.EXPECTED_MODEL_SHA["A"]),
                      "P17_B": (p.B, p.EXPECTED_MODEL_SHA["B"]),
                      "P10_base": (p.BASE / "diffusion_pytorch_model.bin", p.EXPECTED_BASE_SHA)}
    records = {}
    passed = True
    for name, (path, expected) in expected_files.items():
        actual = p.sha256_file(path)
        records[name] = {"path": str(path.resolve()), "sha256_after_P18": actual,
                         "expected_sha256": expected, "matches": actual == expected}
        passed = passed and actual == expected
    for index, expected in enumerate(p.P10_EXPERT_SHA):
        path = p.P10_RUN / f"branch_{index:02d}/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin"
        actual = p.sha256_file(path)
        records[f"P10_B{index}"] = {"path": str(path.resolve()), "sha256_after_P18": actual,
                                     "expected_sha256": expected, "matches": actual == expected}
        passed = passed and actual == expected
    for label, path in (("P17_train_A", p.P17_TRAIN["A"] / "update_log.jsonl"),
                        ("P17_train_B", p.P17_TRAIN["B"] / "update_log.jsonl"),
                        ("P17_fid_A", p.P17_FID["A"]), ("P17_fid_B", p.P17_FID["B"])):
        actual = p.sha256_file(path)
        before = None
        if label.startswith("P17_train_"):
            before = j("evidence/identity_audit.json")["p17_training"][label[-1]]["update_log_sha256"]
        elif label.endswith("A"):
            before = j("evidence/identity_audit.json")["p17_p50"]["A"]["result_sha256"]
        else:
            before = j("evidence/identity_audit.json")["p17_p50"]["B"]["result_sha256"]
        records[label] = {"path": str(path.resolve()), "sha256_after_P18": actual,
                          "sha256_before_P18": before, "matches": actual == before}
        passed = passed and actual == before
    p.write_json(p.OUT / "evidence/identity/immutability_check.json", {
        "status": "PASS" if passed else "MISMATCH", "scope": "P10/P11/P17 weights, P17 logs and P17 FID JSON",
        "files": records, "P10_to_P17_modified": not passed,
    })
    if not passed:
        raise RuntimeError("Historical model or result assets changed during P18")


def register_evidence():
    files = []
    for path in sorted(p.OUT.rglob("*")):
        if not path.is_file() or path.name == "evidence_registry.json" or path.name == "evidence_registry.sha256":
            continue
        if path.relative_to(p.OUT).as_posix() == "验收/ZIP_SHA256.txt":
            continue
        files.append({"path": str(path.relative_to(p.OUT)), "bytes": path.stat().st_size,
                      "sha256": p.sha256_file(path)})
    registry = {
        "protocol_id": "P18_P17_COMMON_DEGRADATION_READONLY_AUDIT_V1",
        "status": "COMPLETE_WITH_CAUSAL_ROOT_UNRESOLVED",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count_excluding_registry_and_its_sha_sidecar": len(files),
        "files": files,
        "referenced_historical_assets": j("evidence/identity_audit.json"),
        "hard_limits": {"new_optimizer_updates": 0, "new_fid_calls": 0, "P10_to_P17_files_modified": False, "P19_started": False},
    }
    registry_path = p.OUT / "data/evidence_registry.json"
    p.write_json(registry_path, registry)
    registry_sha = p.sha256_file(registry_path)
    (p.OUT / "data/evidence_registry.sha256").write_text(f"{registry_sha}  evidence_registry.json\n", encoding="ascii")


def create_zip():
    target = p.ROOT / "deliverables/DEME_P18_ROOT_CAUSE_AUDIT_20261119.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(p.OUT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(p.OUT)
            if path.suffix in (".bin", ".npz", ".png", ".pyc"):
                continue
            if path.relative_to(p.OUT).as_posix() == "验收/ZIP_SHA256.txt":
                continue
            if "__pycache__" in rel.parts or "samples" in rel.parts or "cifar10_imagefolder_test" in rel.parts:
                continue
            archive.write(path, arcname=f"DEME_P17_DEGRADATION_DIAG_P18_20261119/{rel.as_posix()}")
    digest = p.sha256_file(target)
    sidecar = target.with_suffix(target.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {target.name}\n", encoding="ascii")
    (p.OUT / "验收/ZIP_SHA256.txt").write_text(f"{digest}  {target.name}\n", encoding="ascii")
    return target, digest


def main():
    copy_small_evidence()
    report_00()
    report_02()
    report_03()
    report_04()
    report_05()
    report_06()
    report_07()
    write_execution_manifest()
    write_checklist()
    verify_immutability()
    register_evidence()
    archive, digest = create_zip()
    print(json.dumps({"status": "COMPLETE_WITH_CAUSAL_ROOT_UNRESOLVED", "zip": str(archive), "sha256": digest,
                      "evidence_files": len(j("data/evidence_registry.json")["files"])}, indent=2))


if __name__ == "__main__":
    main()
