# P16 与 P17 的关系

P16 的历史 Gate 结果保持原样：`FAIL`，active_bins=`[3]`。P17 是单独预注册的后续实验，明确规定不依赖 Gate 允许训练，使用四支固定 P10 EMA 专家且四个 bin 全部启用。

P16 gate 原文件 SHA256：`ec51608f41416a91629b133977f3f7977fdc01651783c4c7ea0730b69b86193c`。原始 JSON 已以只读副本收入 `evidence/historical/P16_gate_decision.json`。P17 代码记录 Gate 仅作历史上下文，不读取 active_bins 来过滤 Teacher；本轮没有修改 P16 报告、结果或模型。

P17 只比较固定预算的 A（noise-only 继续微调）与 B（在 A 目标上新增四专家输出 KD，λ=0.25），并各做一次 P50 FID-50K。
