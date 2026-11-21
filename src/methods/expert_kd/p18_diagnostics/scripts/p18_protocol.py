#!/usr/bin/env python3
"""Build line-numbered source register and the P10/P17 protocol comparison."""
from __future__ import annotations

import json
from pathlib import Path

import p18_common as p


RANGES = {
    "P10_launch_and_locked_config": ("deliverables/DEME_BASE_SENSITIVITY_20261108/scripts/run_ema_full_deme.sh", [(50, 62), (108, 120)]),
    "P10_trainer": ("deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py",
                    [(525, 595), (625, 635), (656, 663), (909, 963), (982, 1004), (1023, 1049)]),
    "P17_trainer": ("deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/scripts/train_p17.py",
                    [(23, 28), (83, 118), (124, 143), (149, 183), (242, 272)]),
    "P17_shared_input_and_teacher_helpers": ("deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/scripts/p17_common.py",
                    [(162, 215), (220, 237), (266, 310)]),
    "P11_sampler": ("deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_sampling.py", [(111, 130), (338, 348)]),
    "P17_FID_wrapper": ("deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/scripts/run_p17_fid50k.py", [(51, 82), (92, 123), (155, 165)]),
    "P15_historical_P50_wrapper_used_for_context": ("deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/验收/code/historical_refs/P15_P50_wrapper.py", [(1, 62)]),
}


def excerpt(path: Path, start: int, end: int) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(f"{i + 1:5d}  {lines[i]}" for i in range(start - 1, min(end, len(lines))))


def build_refs():
    refs = {}
    snippets = []
    for label, (relative, spans) in RANGES.items():
        path = p.ROOT / relative
        refs[label] = {
            "path": str(path.resolve()), "relative_path": relative,
            "sha256": p.sha256_file(path), "line_ranges": [],
        }
        snippets.append(f"## {label}\nfile={relative}\nsha256={refs[label]['sha256']}\n")
        count = len(path.read_text(encoding="utf-8").splitlines())
        for start, end in spans:
            actual_end = min(end, count)
            refs[label]["line_ranges"].append({"start": start, "end": actual_end})
            snippets.append(f"\n### lines {start}-{actual_end}\n{excerpt(path, start, actual_end)}\n")
    p.write_json(p.OUT / "evidence/source_line_refs.json", refs)
    (p.OUT / "evidence/source/source_excerpts.txt").write_text("\n".join(snippets), encoding="utf-8")
    return refs


def build_matrix():
    identity = p.read_json(p.OUT / "evidence/identity_audit.json")
    train_cfg = {name: p.read_json(p.P17_TRAIN[name] / "run_config.json") for name in ("A", "B")}
    input_manifest = p.read_json(p.P17 / "验收/evidence/data/input_stream_manifest.json")
    p10_run_config = p.P10 / "runs/ema_full_finetune_baseline/run_config.txt"
    p10_run_text = p10_run_config.read_text(encoding="utf-8")
    rows = [
        ("权重起点与合并状态", "每支从 P10 EMA base 独立起步；四个 timestep 区间各自训练 20,000 updates。", "A/B 均从完全相同的 P11 EMA-DeMe s=0.5 合并 Student 起步；A/B 初始 state digest 相同。", "起点与优化历史不同；该实验不隔离此项。"),
        ("目标与 Teacher", "epsilon MSE + 冻结 EMA-base Teacher 的输出一致性 MSE；源码直接求和。", "A=epsilon MSE；B=epsilon MSE + 0.25×四个 P10 专家按 timestep 路由的输出 MSE。", "A/B 只差 B 的专家 KD；P10 与 P17 同时改变 Teacher 类型和损失系数。"),
        ("Teacher 梯度/模式", "P10 base Teacher `requires_grad=False` 且 eval。", "B 的四个 P10 EMA 专家 frozen/eval；A 没有 Teacher。", "状态已由源码及本轮严格加载核实；其因果影响未隔离。"),
        ("参数 EMA 与评价 endpoint", "P10 启用 `EMAModel` 并每次同步 optimizer update；分支 final checkpoint 保存 EMA 参数。", "P17 不创建 EMA shadow；final checkpoint 和 P50 均为 raw Student。", "共同差异之一；没有 raw/EMA 配对 FID 受控对照。"),
        ("timestep 分布", "每 step 按 0.4 概率抽全局 t，否则在当前 250-step branch 区间抽样；批内以互补 timestep 配对。", "每个固定 microbatch 独立从 [0,1000) 均匀抽 t；每个样本配独立 epsilon。", "目标噪声分布不同；未做只改变分布的训练对照。"),
        ("梯度裁剪", "optimizer update 前执行 global norm clip=1.0。", "P17 update loop 无 gradient clipping。", "共同差异之一；日志没有 gradient_norm，不能回推裁剪前梯度。"),
        ("Optimizer state 与参数", "各分支从 base 权重开启新的 AdamW state；全 U-Net 与 Projection 可训练。", "从合并 Student 开启新的 AdamW state；同样训练 36,237,827 个参数、9 个 Projection。", "两者都是新 optimizer；不同之处在于继续起点/没有 P10 动量沿用。"),
        ("Optimizer/LR", "AdamW β=(0.95,0.999), eps=1e-8, wd=1e-6；LR=2e-4 cosine，warmup 500。", "AdamW 参数其余相同；LR=2e-5 cosine，warmup 100，总更新 2,000。", "学习率与 schedule 不同；同样未单独消融。"),
        ("训练预算与批量", "每 expert 20,000 updates；microbatch16×accumulation4，有效 batch64。", "A/B 各 2,000 updates；microbatch16×accumulation4，有效 batch64；每组 8,000 microbatch / 128,000 样本调用。", "预算、目标分布与 endpoint 一起改变；不是等更新次数比较。"),
        ("数据与归一化", "相同 CIFAR-10 train PNG 来源；Resize32、RandomCrop32（同尺寸 no-op）、不翻转、ToTensor 与 Normalize([0.5],[0.5])。", "同一固定 P10 train PNG cache；直接 uint8→float/255→[-1,1]；A/B 事件输入 hash 完全相同。", "像素/归一化语义一致；训练抽样顺序固定方式不同。"),
        ("数值精度与噪声调度", "FP32；1000 step linear DDPM、epsilon。", "FP32；1000 step beta=[0.0001,0.02] linear DDPM、epsilon。", "预注册配置显示相同主要噪声参数；Held-out 和 P17 输入事件会另记录 scheduler。"),
        ("评价模型与采样器", "P11 s=0.5 model；P50 leading DDIM 50-step、eta=0、同 reference 与噪声 bank。", "A/B raw Student；同 root scheduler/reference/timestep 列表、同 3,125 个 P50 noise hashes。", "历史 FID 评价协议元数据一致；固定加载入口探针单独见 02 报告。"),
    ]
    table = [
        "# 01｜P10 与 P17 训练协议差异矩阵", "",
        "## 审计结论", "",
        "P17 A 与 B 使用相同 Student 初始化、训练输入事件、优化器、学习率、噪声 scheduler 与 2,000-update 预算；B 唯一新增训练目标是固定 0.25 的四专家输出 KD。A/B 的差值 −0.151467 FID 是 B 相对 A 的减损。两者共同相对 P11 退化，无法由 A/B 对照分辨 EMA、Teacher consistency、timestep 分布、裁剪、起点或 LR 的单项因果作用。",
        "",
        "| 维度 | P10 原始四专家 | P17 合并后继续训练 | 可能影响与排除情况 |", "|---|---|---|---|"]
    for dim, p10, p17, impact in rows:
        table.append(f"| {dim} | {p10} | {p17} | {impact} |")
    table.extend([
        "", "## 事实核对", "",
        f"- P10 已登记执行配置 SHA256：`{p.sha256_file(p10_run_config)}`；训练启动脚本实际传入 `--use_ema --add_lora_layer --full_unet_finetune`，LR 与 timestep 区间参数见源码行号登记。",
        f"- P17 A/B 输入 manifest SHA256：`{p.sha256_file(p.P17 / '验收/evidence/data/input_stream_manifest.json')}`；其数据集 manifest SHA256 为 `{input_manifest.get('dataset_manifest_sha256')}`，数据目录为 CIFAR-10 train。",
        f"- P17 A/B 记录的共同初始 state digest：`{train_cfg['A'].get('student_initial_state_digest')}`；两条 8,000 条 event hash 序列已按顺序逐条相等，aggregate=`{identity['p17_training']['A']['input_event_aggregate_sha256']}`。",
        "- P17 final 是原始 Student；不存在训练 EMA shadow。日志不含 gradient_norm 字段，不能从损失或 FID 反推梯度裁剪前范数。",
        "- `evidence/source_line_refs.json` 给出可信 P10/P11/P17 源码 SHA256 与行号；本报告将源码差异作为配置事实，不当作因果证据。",
        "",
        "## 因果边界", "",
        "这些机制在 P10→P17 同时改变，且 P11 初始参数本身是 P10 EMA experts 的加权合并结果。现有 A/B 只测试了同一起点和预算下增加专家 KD 的边际差值；它不能识别 P17 相对 P11 的共同退化由哪项差异导致。",
    ])
    path = p.OUT / "验收/01_PROTOCOL_DIFF_MATRIX.md"
    path.write_text("\n".join(table) + "\n", encoding="utf-8")


def main():
    build_refs()
    build_matrix()
    print("source_refs_and_protocol_matrix=COMPLETE")


if __name__ == "__main__":
    main()
