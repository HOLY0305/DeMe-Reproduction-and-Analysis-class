# DeMe-P19 验收总览

状态：**COMPLETE**。固定协议的预检、A/B 训练、两次最终 EMA P50-FID-50K、证据核验与精简 ZIP 均完成。P20 未启动。

## 科研结论

判定：**DUAL_IMPROVEMENT_NOT_OBSERVED**。P11 原始 s=0.5 FID=5.408982766483007；A 最终 EMA FID=6.952119866457963；B 最终 EMA FID=6.999024068164772。B−A=+0.046904201706809，A−P11=+1.543137099974956，B−P11=+1.590041301681765。双重改善判据严格为 B<A 且 B<P11。本结果来自单一训练 seed，不构成统计显著性结论。

## 交付导航

- [资产与协议审计](01_ASSET_AND_PROTOCOL_AUDIT.md)
- [实现、损失与梯度测试](02_IMPLEMENTATION_AND_GRADIENT_TESTS.md)
- [tmux 与恢复审计](03_TMUX_AND_RECOVERY_AUDIT.md)
- [A/B 训练结果](04_PAIRED_TRAINING_A_B.md)
- [FID-50K 结果](05_FID50K_RESULTS.md)
- [科研结论与局限](06_SCIENTIFIC_CONCLUSION_AND_LIMITATIONS.md)
- 机器数据：`data/results.json`、`data/results.csv`、`data/evidence_registry.json`
- 精简包：`deliverables/DEME_P19_STABLE_POSTMERGE_KD_AB_20261119.zip`，外置 SHA256 sidecar。

## 实际执行

- 训练：A=2000、B=2000 optimizer updates；每组 8,000 个配对逻辑输入事件。
- 正式新 FID：A/B 各 1 次，50,000 张、3,125 批；无中途评价或额外 seed。
- 终点：各组 step-2000 EMA；raw checkpoint 仅审计。
- P10–P18 资产仅读；P16 Gate FAIL、P17 退化、P18 根因未决均未改写。
- 完成后停止，没有启动 P20。
