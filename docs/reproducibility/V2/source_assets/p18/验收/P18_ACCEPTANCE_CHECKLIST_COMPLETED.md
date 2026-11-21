# P18 验收核对清单

- [x] 确认研究对象是 P17 A/B，而非 P16 Gate FAIL。混合归档文件已解歧。
- [x] P11 / P17 A / P17 B 三个权重 SHA256 一致，337 tensors/9 Projection 核实。
- [x] P17 两组 2,000 update 日志、8,000 训练输入事件、FID-50K 证据核对。
- [x] 通过源代码与命令对比 P10/P17 的 EMA、Teacher Consistency、timestep sampling、clip、optimizer、LR、初始化/终点。
- [x] 同一 P11 模型经 P11 与 P17 loader 的固定前向/固定采样比较，评价入口 PASS / MISMATCH / UNVERIFIED。
- [x] 原 P11、P17 A、P17 B 在相同 CIFAR-10 test 固定样本/时刻/噪声下完成 4-bin 单步去噪对照，记录输入 SHA。
- [x] 报告 P11→A/B 参数位移主干/Projection、模块归一化 L2。
- [x] 汇总 P17 训练日志并区分 loss 比例与梯度比例。
- [x] 梯度探针如显存允许则报告实际 grad norm ratio/cos；资源受限时明确注明，不虚构。
- [x] 不从 held-out epsilon MSE 推断 FID 数值，不跨模型训练 seed 称统计显著。
- [x] 分开列出“已验证事实”“支持的嫌疑机制”“无法证明的根因”。
- [x] 未修改任何 P10–P17 原始文件。
- [x] 未进行任何新的 optimizer.step 或正式 50K FID。
- [x] 生成独立 P18 目录、报告与证据登记、精简 ZIP/SHA。
- [x] 完成后停止，无 P19 自动执行。


P18 execution record: all required diagnostic stages completed. The optional interpolation was not run. No training, no FID, no P19. Root cause remains causally unresolved.
