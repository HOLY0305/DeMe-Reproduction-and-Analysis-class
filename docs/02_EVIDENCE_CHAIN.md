# DeMe 科研叙事证据链（2026-11-20）

采用 **观察 → 问题 → 受控实验 → 结果 → 下一问题** 组织材料。这里是按科研问题重构的叙事，不等同于实验的真实时间顺序。

| 阶段 | 直接观察与动机 | 正式证据 | 由此引出的研究问题 |
|---|---|---|---|
| 复现 | Google P50 Raw 13.363528，Full DeMe Equal 9.640909，核心方法有本地相对收益，却不等于论文 4.42/3.51 | `provenance/P14_master_snapshot/03_PAPER_CODE_AND_MODEL_PROVENANCE.md`、`06_ALL_EXPERIMENTS_AND_RESULTS.md` | 差距来自模型身份、实现差异还是采样评价？ |
| 权重与评估 | 两套公开权重具有不同 Raw FID；P100 legacy 9 次 prev-step 对齐错误会改变 Raw/Equal 排序 | P14 `07_BASE_AND_SAMPLER_SENSITIVITY.md`；P15 `docs/experiments/01_checkpoint_sampler/P15_corrected_P100.md` | 是否需要在同一基座和同一采样协议下研究合并？ |
| 专家合并 | Google selected 去 B0 方案同时缩小总规模；scale-matched 0.75 FID 9.151351、B0-off normalized 9.863944、Equal 9.640909 | P14 `07_BASE_AND_SAMPLER_SENSITIVITY.md`、`evidence/raw_results/` | 合并收益主要由总尺度而非单独删某专家驱动吗？ |
| EMA scale | 相同四专家 Equal 6.673130，scale=0.5 为 5.408983；corrected P100 Equal 5.444441，s=0.5 为 4.488657 | P11 报告 + P15 corrected P100 | 降低合并幅度是否比改变训练更有效？ |
| 预算分配 MA-BA | Online Merge-aware 10.799407 > 同条件 Equal 10.731214 | P14 时间线、MA-BA 原始 FID JSON | 局部训练效用是否可靠代表最终合并效用？ |
| 专家拆分控制 | Pooled EMA 80K P50 8.031946 vs DeMe Equal 6.673130 | `docs/experiments/04_pooled/` | 专家解耦的收益是否超越共享优化？ |
| L2-SP | Task Vector 范数降约71–81%，但 scale=0.5 FID 5.840133 > 5.408983 | `docs/experiments/05_l2sp/` | 过小的参数位移是否损失有效专家更新？ |
| Min-SNR-5 | Same-scale FID 5.496311 > 5.408983 | `docs/experiments/06_minsnr/` + `data/source_p15/` | 时间步重加权是否与 DeMe 分区重复或改变有效目标？ |
| P17/P18/P19 KD | P17 B 8.099118 < A 8.250585，但都弱于基线；P19 EMA B 6.999024 > A 6.952120；P18 未证实唯一根因 | `docs/experiments/07_expert_kd/` | 合并后继续训练是否破坏已经有利的参数位置？ |
| P20 | 五点固定专家 scale 曲线，s=.5 最低 FID 5.4090 | docs/experiments/08_p20_scale/P20_FINAL_REPORT.md、data/stages/p20_final/data/p20_fid_scale_curve.csv | 限预设网格与单 seed P50 |

## 科学上的三层陈述

**实验事实**：本地 P50 Google Raw→DeMe Equal 改善 27.86%；EMA Raw→DeMe Equal 改善 5.92%；EMA Equal→s0.5 改善约 18.94%。这些都是固定 checkpoint/固定协议的观测值。

**可讨论的机制解释**：专家 Task Vector 方向可能有益，但未缩放的合并幅度可能使最终模型偏离更优参数区域；原基座较强时继续训练可能扰动已有采样轨迹；这两点都是假说，不能被单一训练种子完全确认。

**不可作的推断**：论文作者私下调参导致差距、Google 与 VainF 是严格配对的 EMA/non-EMA、s=0.5 对所有数据集全局最优、额外训练算法在所有配置下无效。这些超出现有证据。

## 强制保持的评价维度

- `base_id`：Google non-EMA / VainF EMA，不可混写。
- `protocol`：P50 leading / P100 legacy / P100 corrected，不可交叉取 FID 差值作方法优劣。
- `samples`：正式 50K 与探索 5K/4,992 区分。
- `merge`：Equal/s=0.5/非均匀合并等，只在**相同合并权重**下归因于训练方法。
- `source`：给出历史 JSON 或对应验收报告，不把本表当原始评估文件。
