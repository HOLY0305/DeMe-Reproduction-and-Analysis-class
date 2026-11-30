# 论文重构交接说明（2026-11-26）

## 当前基准稿

当前已验收稿位于：

- Markdown：reports/paper/figure_redraw_v3/验收/paper_updated.md
- PDF：reports/paper/figure_redraw_v3/验收/paper_updated.pdf
- LaTeX：reports/paper/figure_redraw_v3/验收/paper_updated.tex
- 图表与表格：同目录 figures/、tables/

该版本作为已有内容和图表资产基准保留，不代表已经吸收本轮 E1/E3 的最终叙事。不要覆盖验收原件；下一轮重构应复制到新的版本目录，沿用可复用的图表与表格。

## 新版必须完成的内容

1. 将主问题明确改为“固定专家集合下的合并尺度敏感性与低维校准”，而不是笼统讨论训练干预和合并位置。
2. 在引言中准确说明 DeMe 原文已做静态多维权重网格搜索；本文增量是受控尺度分析、几何诊断及低维校准性能—评价成本对照。
3. 补入 E1：Gram 第一主方向50.38%、平均更新与第一主方向cos=0.99643677、平均更新平方范数约99.29%投影在主方向；并写清这些数据不证明有害过度累积。
4. 补入 E3：单维5候选、受限多维17候选；FID-50K分别5.408982766和5.270170124；单维取得多维基线改善量约90.11%，逻辑候选评价量为29.41%。
5. 区分探索FID-4992和赢家确认FID-50K。
6. 把 P5 实验分清：Adapter-only系数transfer已执行；B0/B1训练因素2×2 factorial未执行；Full DeMe历史scale-matched结果独立引用。
7. 删除或改写任何把共享方向有害累积写成已证实因果的句子。
8. 搜索成本主报告候选数和逻辑图像评价量；不写“实测加速20.54倍”，异常墙钟耗时放附录透明说明。
9. MA-BA、Pooled、L2-SP、Min-SNR、KD保留为补充实验，压缩正文篇幅，所有负结果限定于已测设置。
10. 保留已有真实图表与CSV；若图表数值需更新，必须由真实数据源重新绘制，不得手工改图中数字。

## 新版写作依据（优先级）

1. docs/01_research_narrative/FINAL_NARRATIVE_v1.0.md
2. docs/10_FINAL_CONSENSUS_AND_LIMITATIONS.md
3. docs/09_FINAL_EVIDENCE_AND_RESULTS.md
4. reports/paper/FINAL_PAPER_OUTLINE.md
5. evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/
6. 既有验收稿 paper_updated.md/pdf/tex 与原图表资产

## 不得改变的结果边界

- P50五点网格s=0.5是已测五点中的最低值，不是连续全局最优。
- corrected P100使用P50预先确定的s=0.5，不是在P100上重新搜索。
- 多维赢家FID更低；单维优势是候选评价量少且获得接近的基线改善，不是FID优于多维。
- 17点受限多维候选不代表完整权重空间。
- 共同主方向是几何诊断，不等于证明其有害。
- 不同base与不同采样协议的FID不直接比较。
