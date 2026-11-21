# 数据组织规则

- source_p15/：P15 原始机器可读结果、min-SNR checkpoint registry、corrected P100 结果。
- source_p16_p17_mixed/：物理源文件夹混合了 P16 gate 和 P17 A/B，按各自 protocol_id 与验收报告区分，不可按 filenames alone 判断。
- summary/selected_results.csv：整理过程中形成的 23 行跨实验结果**二次摘要**；来源列指出原始报告，数值不可替代正式 result.json。
- P14 的完整 133 条历史评估登记与原始 JSON 在 provenance/P14_master_snapshot/data/ 和 evidence/。
- P18、P19 实际原始数据与 P20 尚待补充，缺失记录在 docs/05_MISSING_ASSETS.md。

**不要混合 P50 leading、P100 legacy、P100 corrected。不要将 5K 探索 FID 当作 50K 正式值。**
