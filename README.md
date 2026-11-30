# DeMe 扩散模型复现与分析

本仓库整理 DeMe 的 P0–P20 历史实验、E1 专家更新几何诊断与 E3 性能—搜索成本对照材料。项目不包含模型权重、优化器状态、完整 50K 生成图像缓存或 CIFAR-10 原始数据。

## 当前论文与研究结论

- **公开匿名论文包**：[`reports/paper/final_submission_public/00_ARTIFACT_INDEX.md`](reports/paper/final_submission_public/00_ARTIFACT_INDEX.md)，含中文论文、28 页 PDF、LaTeX 分章源、参考文献、图件和绘图数据。姓名、学号及其他个人提交信息仅保留在本地个人版本。
- **冻结研究叙事**：[`docs/01_research_narrative/FINAL_NARRATIVE_v1.0.md`](docs/01_research_narrative/FINAL_NARRATIVE_v1.0.md)。
- **最终证据与结果**：[`docs/09_FINAL_EVIDENCE_AND_RESULTS.md`](docs/09_FINAL_EVIDENCE_AND_RESULTS.md)。
- **研究共识与限制**：[`docs/10_FINAL_CONSENSUS_AND_LIMITATIONS.md`](docs/10_FINAL_CONSENSUS_AND_LIMITATIONS.md)。
- **论文修订交接**：[`docs/11_PAPER_REVISION_HANDOFF.md`](docs/11_PAPER_REVISION_HANDOFF.md)。
- **E1/E3 完整证据包**：[`evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/00_ARTIFACT_INDEX.md`](evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/00_ARTIFACT_INDEX.md)。
- **E3 逐候选 CSV**：[`data/summary/e3_scale_search_results_20261126.csv`](data/summary/e3_scale_search_results_20261126.csv)。
- **E3 性能—成本图**：[`reports/figures/fid_vs_search_cost_e3.svg`](reports/figures/fid_vs_search_cost_e3.svg)。

核心结果：固定四个 VainF EMA 时间步专家和 P50 五点尺度网格中，s=0.5 的确认 FID 为 5.4089827665，Equal s=1 为 6.6731304057；corrected P100 中直接迁移该尺度后，FID 为 4.4886572043，Equal 为 5.4444408311。Gram 第一主方向占四专家总更新能量 50.38%，平均任务向量与该方向的余弦相似度为 0.99643677。嵌套候选比较中，五点尺度校准与受限 17 点搜索的 FID 分别为 5.4089827665 和 5.2701701240；逻辑探索图像量分别为 24,960 和 84,864。该候选空间不是完整连续权重搜索，运行时间记录不用于声称标准化加速倍数。

## 目录导航

- `src/`：训练、模型、合并、采样和评价实现。
- `configs/`：实验配置。
- `data/`：结果表与阶段数据。
- `docs/`：实验、研究叙事和复现文档。
- `evidence/`：E1/E3 验收证据。
- `assets/paired_samples/`：配对样本图像及清单。
- `provenance/`：来源与历史快照索引。
- `reports/`：图表与公开论文包。
- `vendor/`：上游代码来源说明；不重复分发上游源码快照。

## 数据与复现边界

结果按基座、训练配置和采样协议分别保存。P50 leading DDIM、P100 legacy 与 corrected P100 不混合。FID-4992 用于候选筛选，FID-50K 用于赢家确认。完整 checkpoint、50K 生成图像和本地机器运行日志不在公开仓库内；可用复现材料和证据边界见 `docs/reproducibility/V2/` 及论文包的索引。
