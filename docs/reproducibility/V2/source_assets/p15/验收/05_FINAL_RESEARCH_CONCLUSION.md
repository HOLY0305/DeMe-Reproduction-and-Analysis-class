# P15 最终科研结论

## 1. Corrected P100 矩阵补全

| 基座 | 模型 | P100 corrected FID-50K | 与同基座 Raw 的差值 |
|---|---|---:|---:|
| Google non-EMA | Raw | 10.6556376921 | — |
| Google non-EMA | DeMe Equal | 8.5167714860 | −2.1388662061（−20.07%） |
| VainF EMA | Raw | 5.6104393031 | — |
| VainF EMA | DeMe Equal | 5.4444408311 | −0.1659984720（−2.96%） |
| VainF EMA | DeMe scale 0.5 | 4.4886572043 | −1.1217820988（−19.99%） |

A1/A2 两个 non-EMA 单元使用相同的 100-step corrected DDIM、scheduler、reference 和逐 batch 初始噪声。A3 与历史 EMA Raw/Equal corrected P100 精确匹配噪声 bank。scale 0.5 是此前由 P50 实验固定的候选，不是对 corrected P100 独立搜索所得。P100 结果不能与 P50 或 P100 legacy 混在一起推断采样步数效应。

## 2. Min-SNR-5-DeMe 训练与 P50 评价

四个专家均从同一 VainF EMA 基座独立初始化，各完成 20,000 optimizer updates，合计 80K。训练进程时间合计 31,746.45 秒（8.818 GPU 小时）。固定 `gamma=5` 只加权逐样本 epsilon noise-prediction MSE；Teacher consistency、DeMe sampling 和其余配置保留。B1、B2 两项 50K P50 评价均通过噪声 hash 核验，与历史 Raw EMA、DeMe Equal、scale 0.5 对应 bank 精确一致。

| 模型 | 合并权重 | P50 FID-50K | 与原 DeMe 同系数差值 | 与历史最佳 5.4089827665 的差值 |
|---|---|---:|---:|---:|
| 原 DeMe Equal | `[0.25]*4` | 6.6731304057 | — | +1.2641476392 |
| 原 DeMe scale 0.5 | `[0.125]*4` | 5.4089827665 | — | 0 |
| Min-SNR-5-DeMe Equal | `[0.25]*4` | 6.8813788954 | +0.2082484897（更差） | +1.4723961289 |
| Min-SNR-5-DeMe scale 0.5 | `[0.125]*4` | 5.4963107176 | +0.0873279511（更差） | +0.0873279511 |

Min-SNR 两个合并模型都比 Raw EMA 7.0927834750 更好，但没有超过同系数的原 DeMe，更没有打破历史最佳。结论是：固定的 Min-SNR-5 与 DeMe 组合在本轮设置中没有显示相对于原 DeMe 的收益；这不等于证明其他 γ、模型或数据设置下均无效。Min-SNR 为已有 ICCV 2023 方法，本轮属于组合适配实验，不声称算法原创。

## 3. 对 DeMe 主线的补充判断

- corrected P100 下，Google non-EMA DeMe Equal 仍改善 Raw，补足了此前交叉矩阵的空缺。
- VainF EMA 的 scale 0.5 候选在 corrected P100 下仍有明显优势，但尺度来自历史 P50 选择，不能称作 corrected P100 最优。
- Min-SNR 改变了训练过程，但同尺度比较结果为负；不应只拿 Min-SNR scale 0.5 对比原 Equal 来夸大收益。
- 项目已有 Pooled 80K 和 L2-SP-DeMe 结果继续保留：Pooled 单轨迹未优于 DeMe；固定 `lambda=1e-6` 的 L2-SP 缩小了参数偏移但未改善同系数 DeMe。
- 这些是有限训练轨迹、固定 checkpoint 和单训练 seed 下的结果，不证明 DeMe 对所有预训练基座或设置普遍更优，也不支持跨种子显著性主张。

## 4. 协议、身份和证据

本轮五项新增正式 FID 均为 50K，使用 reference SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`、pytorch-fid 0.3.0 / InceptionV3 pool3。A1–A3 使用 P100 corrected evaluator SHA256 `a314e540d2e7ebf89092ab1efc191566249039add55c3e4f9469b29e50d8d545`、P100 sampler SHA256 `65dd25b865a0ae339d900e353903afa0c4447eaf8981a04d910136068b2aacc9`。B1/B2 使用 P50 wrapper SHA256 `bab83d68a24607214c74e022056b775532d572df8752f4cc318b82917abdb3a6`，并使用相同 P11 evaluator。完整模型 hash、scheduler、noise bank、耗时与原始 JSON 见 `data/p15_results.csv` 和 `evidence/`。

B1 生成曾于 39,136 张时中断一次，原日志无 traceback，根因 UNKNOWN；随后从固定 seed 和完成 batch marker 恢复，最终获得完整 50K 和 FID。B2 正常完成。五次正式评估共生成 250,000 张图像；不将它们复制进验收 ZIP。

## 5. 最终课程表述

本轮可报告为：补齐两基座的 corrected P100 对照，并评估 Min-SNR-5 loss weighting 与 DeMe 的训练型组合。可以报告其真实实现、训练预算和正负结果；不能称其为全新算法，也不能将单训练 seed 的 FID 差异描述为统计显著。P15 的验收资料作为 P14 Master Archive 的增量补充，P14 原件保持不变。

**P15 按预定范围完成。无后续训练、gamma 搜索、额外采样协议或其他新实验自动启动。**
