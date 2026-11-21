# P10 基座敏感性研究判断

## 待回答问题

主估计量是固定采样协议下的 DeMe 增益：

`Delta(base, protocol) = FID_DeMe - FID_Raw`

负值表示 DeMe 后 FID 降低。对照 non-EMA 和 VainF EMA 两个实际公开权重来源；不把该差异解释成 EMA averaging 的单独因果作用，因为两份权重未证明是同一步配对的 EMA/non-EMA checkpoint。每个基座只有一条 DeMe 训练轨迹，不能据此声称跨 seed 普适。

## Gate

- **CONTINUE**：EMA 基座上 DeMe 仍有明确质量改善，而且两基座的收益模式差异足以形成可区分假设；再决定是否需要同基座普通微调对照或独立训练 seed。
- **NARROW**：观察到的效应方向依赖基座/协议，但 EMA 上的增益不一致，且训练轨迹仅一条、P100 有已知采样索引错位；只建议能区分这两类不确定性的窄化验证。
- **STOP_THIS_HYPOTHESIS**：EMA 上未见值得继续的 DeMe 收益，且没有可复核的基座依赖模式；保留真实负结果，停止当前基座敏感性假设。

## P10 实测结果与 Gate

完整矩阵和原始 JSON 见 [03_TWO_BASE_FID_MATRIX.md](03_TWO_BASE_FID_MATRIX.md)。DeMe Equal 相对 Raw 的差异如下（负 Delta 表示 FID 改善）：

| 基座 | P50 Delta | P100 Delta |
|---|---:|---:|
| Google non-EMA | −3.722618（−27.86%） | −1.775757（−17.61%） |
| VainF EMA | −0.419653（−5.92%） | +0.337871（+7.69%） |

**建议 Gate：NARROW。** 这组固定 checkpoint 结果显示 DeMe 的观察到的收益随基座和采样协议而变：Google non-EMA 在两个协议下均有较大改善；VainF EMA 在 P50 有较小改善，在 P100 则略差于 Raw。P100 的 Raw/DeMe 各自使用完全相同的 3,125 批初始噪声；P50 EMA Raw/DeMe 也哈希完全匹配。这个方向差异足以保留“基座/协议敏感性”的可检验问题，但单个训练轨迹与单次 50K FID 不足以支持跨种子或普适结论。

下一阶段若恢复，应先窄化到一个明确问题：在固定 VainF EMA 基座和同一自洽采样协议下，确认 DeMe 的增益是否稳定；P100 需先处理其 9 个已知 `prev_timestep` 错位，避免将 P9 endpoint sampler 行为当作一般 100-step DDIM。之后如有必要，再用普通微调对照区分 DeMe task-vector 合并与继续训练收益。本轮不自动启动任何后续训练或评估。

## 推断限制

1. A/B 的原始 checkpoint 来源不同，不能归因于纯 EMA 操作。
2. 每个基座只完成一条 DeMe 轨迹；模型训练 seed 方差未知。
3. P50 与 P100 的 timetable、端点和 scheduler 行为不同；跨协议差值不是单独改变步数的处理效应。
4. 如果新评估使用相同随机噪声，其差异是同一批生成噪声下的模型/协议对照；50K 图像的 paired bootstrap（若之后计算）只度量固定模型的有限样本波动。
5. P10 仅固定 Equal 合并权重；不从本轮结果外推最优权重或归因单支 Task Vector 贡献。
6. non-EMA 与 EMA 分别是不同公开来源的权重快照，不是已证明同一训练过程的 EMA/non-EMA 配对；故基座差异不等于 EMA averaging 的因果效应。
7. P100 每个 Raw/DeMe cell 内使用相同错误 timetable 和初始噪声，仍可作该固定协议下的模型对照；P50↔P100 的差异同时含 endpoint/transition 实现差异，不能归因为单独增加步数。
