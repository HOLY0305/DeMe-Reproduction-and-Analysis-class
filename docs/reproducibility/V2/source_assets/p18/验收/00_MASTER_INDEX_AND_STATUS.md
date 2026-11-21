# 00｜P18 主索引与验收状态

**任务状态：已完成；根因因果关系未能唯一确定。** 本轮只读核查及固定模型无更新诊断已结束。未执行 optimizer update、未运行任何 FID、未改写 P10–P17 历史文件、不启动 P19。

## 研究结论摘要

| 模型 | P50 FID | 相对 P11 | 结论 |
|---|---:|---:|---|
| P11 EMA DeMe s=0.5 | 5.408982766483 | — | 历史基线 |
| P17 A raw Student | 8.250585481489 | +2.841602715006 | 退化 |
| P17 B raw Student | 8.099118476988 | +2.690135710505 | 退化；相对 A 为 -0.151467004501 |

B 比 A 低 0.151467 FID，但仍比 P11 高约 2.690136；蒸馏没有恢复基线性能。

## 验收状态

- 身份审计：**PASS**；三个 Student Checkpoint 与 P10 base、四个 P10 EMA experts 的 SHA 均匹配。
- P11/P17 评价路径探针：**PASS**；ε 输出逐元素相同，P50 两批固定噪声生成图与历史 P11 图逐像素相同。
- P10/P17 协议差异矩阵：已完成；P10 EMA、base Teacher consistency、timestep 混合与配对、gradient clipping、初始化、LR、预算和 endpoint 等多项机制共同变化，无法单独归因。
- 固定测试集 ε-MSE：**PASS**；4,096 个共享输入事件、1,000 次按图像聚类 bootstrap 已完成。A/B 总体等权四区间 MSE 略低于 P11，低 timestep 区间出现局部误差上升；与 FID 排序不等价。
- 梯度机制：**PASS**；实际取得 8 个固定 P17 microbatch 梯度，未创建 optimizer、未执行 step。
- 参数位移：P11→A 相对 L2=0.327001%；P11→B=0.323932%；未发现非参数 buffer 变化。
- 根因判断：**CAUSAL_ROOT_CAUSE_UNRESOLVED**。没有单因素受控消融，不能将任何共同配置差异写成确定根因。

| Taskbook 判定标签 | P18 结果 |
|---|---|
| `TECHNICAL_MISMATCH_CONFIRMED` | 未确认；固定 P11 loader/sampler 对齐 PASS |
| `DENOISING_REGRESSION_OBSERVED` | 局部低-t bin 有误差上升，整体等权四-bin MSE 未观察到退化 |
| `COMMON_TRAINING_DIFFERENCES_IDENTIFIED` | 已确认；多项机制共同变化 |
| `KD_GRADIENT_EFFECT_QUANTIFIED` | 已完成；8 个固定 microbatch |
| `CAUSAL_ROOT_CAUSE_UNRESOLVED` | 是；缺少单因素训练/FID 对照 |

## 报告与数据

- [01｜P10/P17 协议差异矩阵](01_PROTOCOL_DIFF_MATRIX.md)
- [02｜评价路径审计](02_EVALUATION_PATH_AUDIT.md)
- [03｜训练轨迹与参数审计](03_TRAINING_AND_PARAMETER_AUDIT.md)
- [04｜Held-out epsilon 诊断](04_HELDOUT_EPSILON_DIAGNOSTIC.md)
- [05｜KD 梯度机制审计](05_GRADIENT_MECHANISM_AUDIT.md)
- [06｜根因判断与限制](06_ROOT_CAUSE_DECISION_AND_LIMITATIONS.md)
- [07｜P14–P17 交接补充](07_P14_TO_P17_HANDOFF_ADDENDUM.md)
- 关键 CSV：`../data/update_window_summary.csv`、`../data/module_delta.csv`、`../data/heldout_bin_mse.csv`、`../data/gradient_probe.csv`。
- 机器可读审计：`../evidence/identity_audit.json`、`../evidence/evaluator_probe.json`、`../evidence/weight_delta_audit.json`、`../evidence/heldout_probe.json`、`../evidence/logs/gradient_probe_status.json`。
- 证据索引：`../data/evidence_registry.json`；任务书、预注册和原始 checklist 保存在 `../evidence/preregistration_source/`。

## 执行边界

P18 对 P10–P17 所有资产只读。P17 原始日志和评价 JSON 的小型副本收录于 P18 `evidence/`，并与来源 SHA 核对；Checkpoint、50K 样本和 CIFAR-10 图像没有复制进精简 ZIP。完成后实验停止。
