# 公平对照与消融矩阵（计划，尚未运行）

统一数据划分、初始 checkpoint、diffusion schedule、随机 seed、batch、优化器、adapter/channel projection 配置、采样器、merge operator 与校准/最终样本规则。每个方法都报告实际 optimizer updates、总 GPU seconds、每 update 秒数、峰值 allocated/reserved memory、校准和评测开销。分别做 matched-updates 与 matched-wall-clock 两种比较。

| ID | 方案 | 目标 / 计算预算 | 要回答的问题 | 状态 |
|---|---|---|---|---|
| P | 公开 pretrained DDPM | 仅单模型评测，无重训；只作诊断参考 | 预训练性能起点 | 未运行 |
| B0 | 原始等量 DeMe：4 个分支各 20k updates，合计 80k | 正式课程 baseline；保留三种核心训练机制和 task-vector merge | DeMe 复现基准 | 未运行 |
| B1 | 全 timestep 单模型 fine-tuning | 总预算 80k updates，另做时间匹配 | 训练总量增加是否足以解释收益 | 未运行 |
| B2 | 分支局部验证 MSE 斜率/单位时间贪心分配 | 与 B0 同总 updates、同 walltime 分开报告 | 非 merger 信号的朴素调度基线 | 未运行 |
| B3 | Random branch budget | 相同分支上下界及总预算 | 排除“任何不均匀分配都有效” | 未运行 |
| M | MA-BA merged-calibration reward allocation | 所有 calibration/merge/sample 费用计入 B | 候选方法效果与成本 | 未运行 / novelty unresolved |
| A1 | 与 M 相同调度器，移除 merged reward，改用 local denoising signal | 与 M 配对 | merge feedback 的因果贡献 | 未运行 |
| A2 | 校准集 exhaustive/oracle checkpoint 组合上界 | 不作为可部署方法；仅用 calibration，不访问 final set；效率比较单独 | MA-BA 距离可达上界 | 未运行 |

## 设置和重复

- C-line 先用许可核实后的 CIFAR-10 与官方 32×32 DDPM：论文 CIFAR-10 为 N=4、每支 20k iterations、batch 64、LR 2e-4、p=0.4。
- R-line 目标第二个有意义的 diffusion 设置，如 LSUN-Church 或另一噪声 schedule/骨干。须先确认数据来源、训练/评测版本、再分发限制和资产下载成本；不能把 HF 数据卡现有上传直接视为授权。
- R-line 目标不少于 3 个 seeds。每个 seed 同一初始化、同数据划分；配对对照。C-line 最小完成度可先在一个数据设置复现并报告限制，仍需课程指定的独立训练改进、对照、消融及报告。
- 校准样本与 final test 样本分离，最终 FID/KID 不得用于选分配、merge weights 或停止阈值。Calibration-only oracle 也不得读取 final test。
- DeMe 论文使用 5k 样本 FID 作 merge coefficient search，最终报告 FID-50K，DDPM 使用 50-step DDIM。计量本轮候选方法时需按相同生成协议并将搜索成本记入 B。

## 解释纪律

所有行状态均为“未运行”。本表是方案而非结果，不能用模型规模、理论更新数或 smoke update 替代真实效果证据。若资源不允许第二设置/三个 seed，明确收窄论文结论并将 R-Gate 维持为未通过。
