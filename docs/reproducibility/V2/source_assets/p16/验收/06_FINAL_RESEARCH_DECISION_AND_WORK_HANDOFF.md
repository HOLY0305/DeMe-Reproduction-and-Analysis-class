# P16 最终科研判断与交接

## 研究判断

固定机制诊断仅在 B3 `[750,1000)` 观察到达到预设阈值的 Teacher epsilon-MSE 优势；B0–B2 未达到 1% relative gain。Active bin 数为 1，预注册至少需要 2，因此 P16 gate FAIL。结果说明这次固定诊断没有支持足够广的 timestep 专家蒸馏覆盖；它不评价训练后 FID，也不证明其他配置必然无效。

**蒸馏模型是否同时优于原始 DeMe s=0.5（FID 5.408983）和同预算普通继续微调模型：否，本轮没有训练出蒸馏模型，也没有训练 A 或测量 FID，因此不能报告它同时优于两个对照。** 更准确的结论是：本轮未获得关于这项双重优势的训练证据；不是测得蒸馏模型 FID 比两者差。

课程或论文材料应报告 gate 的预注册失败、四组 epsilon MSE 和未执行训练/FID；不得写成“得到更强训练算法”、统计显著或全球首创。DeMe 原始训练含 consistency distillation，合并后蒸馏已有先行工作。

## P14/P15 增量交接

- P14 Master Archive 原件仍在 `deliverables/DEME_PROJECT_MASTER_ARCHIVE_20261115.zip`，SHA256 `0c4867214ed55864fbaab03656a2692faa0bfb584acf589b69d262e9ba89ea88`。
- P15 的增量归档和结论仍在 `deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/验收/06_P14_ARCHIVE_HANDOFF_ADDENDUM.md` 与 `05_FINAL_RESEARCH_CONCLUSION.md`。
- P16 仅新增本目录中的增量结论和证据；未改写 P14/P15 原件，也不启动 P17。

本轮工作按固定预算结束。后续工作不属于本轮验收范围。
