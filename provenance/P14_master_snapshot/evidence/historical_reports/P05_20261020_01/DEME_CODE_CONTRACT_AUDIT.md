# DeMe 代码契约审计（P0.5）

此文件满足原任务书的 `DEME_CODE_CONTRACT_AUDIT.md` 交付项；修复 diff 和 S1–S7 的详细状态见 `CODE_PATCH_AND_CONTRACT.md`，CPU 测试结果见 `CPU_TEST_REPORT.md`。

## 原始训练链路

训练入口 `source/original/train_unconditional_deme.py` 读取 pretrained 或 scratch UNet、按 timestep 范围抽样、计算 epsilon/sample loss 与 consistency KD、用 Accelerate backward/optimizer/scheduler、周期 checkpoint、EMA、最终 pipeline。分支选择参数在 parser；`lsun_church_deme.sh` 运行四个时间段且写 200k 上限。仓库自带 Diffusers 0.15.0.dev0 自定义 U-Net 提供 `mid_feat/down_feat/up_feat/vis_feats` 并插入 identity channel projections。

## 原始缺陷和修改摘要

- **S1 stop**：旧代码 `global_step > args.num_iters` 才 end_training 且未 break；现在 `>=`、嵌套 break、达到上限立即保存最后一份 state。
- **S2 counts**：旧 epoch sizing/scheduler length 混淆 microbatches 与 optimizer updates。现在累积换算、scheduler update horizon 一致；fp16 optimizer overflow skip 时不推进 global_step/EMA/checkpoint；有限重试 epoch 后若没达目标明确失败。
- **S3 resume**：checkpoint 名只接受 checkpoint-N；Accelerate 存模型/优化器/scheduler，EMA 注册；step 从路径恢复。完整 round-trip 缺 torch，状态仍 BLOCKED。
- **S4 trainables**：旧代码把 `model.parameters()` 全部给 optimizer，base UNet 不冻结。新 LoRA 模式冻结 base、只给 trainable params 建 optimizer，首个非跳过 update 记录非零梯度与真实变更 tensor 名。实际日志待 GPU。
- **S5 teacher/KD**：冻结 teacher 并 eval；teacher forward no-grad；Mid KD 对 mid_feat 而非 final RGB；loss+kd_loss 回传 student。运行级 gradient tests skipped。
- **S6 task vectors**：键集合、shape、dtype 必须一致；merge checkpoint strict load；int64/uint8 buffer 在 delta 中保留 base 值。torch 数值测试 skipped。
- **S7 adapters**：按 config 宽度动态建 ModuleList，no_grad identity 初始化，forward 检查插入数；mid adapter 采用配置通道。不同配置 forward/save/load 测试 skipped。

## 准确步数检查范围

`tests/test_contracts.py` 中 N=5, accumulation=1/4 的测试调用标准库 step-counter 模拟，helper 检查正好 N 次后停止。该测试不启动 Accelerate trainer，也不验证 CUDA overflow 或真实 model parameter update。源码文本保护和语法检查为 PASS；真实训练合同仍 PARTIAL/BLOCKED。

## 原始 task-vector 风险

原 `task_vectors.py` 运算遇到不一致键时 warning 后跳过，并以 strict=False 加载，可能得到不完整融合模型。原 `merge.py` 覆盖 `origin_path`，权重与支路用 zip 组合可能静默截断，`[0.1,0.1,0.2,0.5]` 总和为 0.9。补丁保留原系数含义但严格校验输入和 shape/dtype/key，不静默归一化或跳过。

## 最终结论

P0.5 patch 作为可审阅的源代码差异已完成；临时应用/逐文件对比和静态编译通过。关键运行合同未获 CPU torch 或 GPU 实测，因此 `PATCH_STATUS=PATCHED_RUNTIME_UNVERIFIED`，不得作为可安全启动正式训练的最终包。没有进行任何正式训练。
