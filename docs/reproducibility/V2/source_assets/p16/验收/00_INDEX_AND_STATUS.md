# DeMe-P16 验收索引与状态

## 状态

**P16 已按预注册机制门槛结束：gate FAIL。** Student 与四支 P10 EMA 专家身份、严格加载和前向核验通过；固定 512 张 test 图像诊断完成。只有 B3 一个区间达到 active 条件，少于要求的两个区间。

因此本轮 **A/B 正式训练均未启动，optimizer updates 为 0；P16 FID-50K 执行 0 次**。没有 P16 蒸馏模型，也没有新的普通继续微调模型。实验到此停止，不启动 P17。

锁定决策：[`data/gate_decision.json`](data/gate_decision.json)，SHA256：
`ec51608f41416a91629b133977f3f7977fdc01651783c4c7ea0730b69b86193c`。

## 阅读顺序

1. [`01_ASSET_IDENTITY_AND_FORWARD_AUDIT.md`](01_ASSET_IDENTITY_AND_FORWARD_AUDIT.md)：Student、P10 四专家来源、权重和 strict-load/forward 结果。
2. [`02_GATE_DIAGNOSTIC.md`](02_GATE_DIAGNOSTIC.md)：固定输入、指标、active_bins 和门槛判定。
3. [`03_METHOD_IMPLEMENTATION.md`](03_METHOD_IMPLEMENTATION.md)：预注册方法定义、实际执行范围与科研定位。
4. [`04_CONTROLLED_TRAINING.md`](04_CONTROLLED_TRAINING.md)：训练未执行记录及固定训练协议。
5. [`05_FID50K_RESULT.md`](05_FID50K_RESULT.md)：P16 未做 FID；列出历史 s=0.5 结果作为基准。
6. [`06_FINAL_RESEARCH_DECISION_AND_WORK_HANDOFF.md`](06_FINAL_RESEARCH_DECISION_AND_WORK_HANDOFF.md)：研究结论与 P14/P15 增量交接。

机器可读证据在 [`data/`](data/)，轻量原始记录在 [`evidence/`](evidence/)，本轮实际运行脚本在 [`code/`](code/)。Linux 原始 gate 路径为 `deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118/runs/gate/`。

## 运行事故记录

第一次脚本启动在读取 GPU 空闲显存字段时出现 `KeyError: 'free_mib'`，当时未加载模型、未执行 forward、未生成训练或评价结果。修正字段后按同一组固定 seed 完成唯一一次诊断。第一次启动的失败 JSON 保存在 [`evidence/gate_attempt_001_technical_failure.json`](evidence/gate_attempt_001_technical_failure.json)；该技术错误不作为科学 gate 结果。

**最终判定：机制诊断完成，P16 gate FAIL，未训练、未做 FID，P16 结束。**
