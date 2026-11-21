# 源码补丁与训练契约审计

## 补丁状态

`PATCH_STATUS=PATCHED_AND_APPLY_VERIFIED; RUNTIME_PARTIAL/BLOCKED`。差异单独放在 `patches/DeMe_P05.patch`，原始只读源码位于 `source/original/`，工作副本位于 `source/patched/`。`logs/patch_apply_verify.log` 记录补丁在临时可写副本应用成功，6 个变更源码文件逐字节匹配；`logs/py_compile.log` exit 0。补丁没有升级依赖或重构框架。

## S1–S7

| 契约 | 原始问题及证据 | 补丁与静态证据 | 当前验收 |
|---|---|---|---|
| S1 最大更新数精确停止 | 原训练循环 `source/original/train_unconditional_deme.py:922-932` 只在 `global_step > num_iters` 时调用 end_training，未 break，且晚一更新才触发。 | 新 `OptimizerStepLimit` 在 `deme_contracts.py:32-49` 使用 `>=`；训练循环在 `train_unconditional_deme.py:736-740, 978-990` 双层 break，达到上限时保存最终 checkpoint。 | helper 模拟测试通过；真实 Accelerate 训练 BLOCKED。 |
| S2 梯度累积和 global_step | 原代码仅在 `sync_gradients` 时增加步数，但 scheduler horizon/epoch sizing 与累积步数不一致（原文件 622-651）；fp16 overflow 时 sync 并不保证参数已更新。 | 更新数按 microbatch/accumulation ceil 计算（`deme_contracts.py:7-21`）；scheduler 使用 optimizer updates（训练脚本 653-659）；仅在 sync 且 `not accelerator.optimizer_step_was_skipped` 时增加计数、推进 EMA/存档（934-971）；溢出时记录且 global_step 不变。为溢出保留有界额外 epoch，耗尽仍未达标则明确报错（738 起、987-991）。 | CPU 模拟 1 与 4 累积通过；Accelerate/fp16 实测 BLOCKED。 |
| S3 保存恢复一致 | 原代码调用 `accelerator.load_state`，路径解析宽松；EMA 未注册 checkpoint，恢复状态无 round-trip 证据（原文件 671-685）。 | strict checkpoint 名解析（`deme_contracts.py:52-60`）；Accelerate 管理模型/优化器/scheduler，EMA 注册（训练脚本 558-569），计数由 checkpoint-N 恢复（727-733）；最终 update 强制存完整状态（942-971）。 | model/optimizer/scheduler/EMA 与步数一致性测试存在但因 torch/Accelerate 缺失 skipped；BLOCKED。 |
| S4 requires_grad、梯度、更新参数 | 原代码默认优化器接收所有模型参数（原文件 573-580），teacher 未冻结；没有实测参数审计。 | LoRA 情形先冻结基座再解冻 adapters（patched 529-547）；optimizer 仅接收 trainable 参数并记录数量（599-611、671-680）；首个成功 update 输出非零梯度参数和实际变化参数（916-941；helper `deme_contracts.py:70-91`）。 | 代码路径和静态编译通过；实际梯度/变化记录只能在训练日志中产生，当前 BLOCKED。 |
| S5 teacher 冻结、student 反传 | 原代码 KD forward 在 `torch.no_grad()` 下运行 teacher，但 teacher 参数没有全局冻结，Mid KD 错把 student 最终 RGB 输出与 teacher 输出投影比较（原文件 840-853）。 | teacher 设 `requires_grad_(False)`、`eval()`（patched 554-555）；no-grad helper；Mid KD 对齐 `mid_feat`（patched 884-897）；反向目标仍为 `loss+kd_loss`（914）。 | 静态满足预期；student 梯度和 teacher 无梯度测试 skipped，BLOCKED。 |
| S6 task vector 键/shape/dtype | 原 `task_vectors.py:22-26, 28-37, 62-75` 可能忽略额外键、打印 warning 后跳过并用 `strict=False` 加载。 | `_validate_tensor_mappings` 对键集合、形状、dtype 严格失败（patched `task_vectors.py:5-27`）；apply 校验键集合与 tensor，然后 `strict=True`（88-115）；merge checkpoint 使用 `strict=True`，并核对权重数量/有限性（`merge.py:25-61`）。int64/uint8 buffer 不组成 delta，应用时保留 base buffer。 | 静态与编译通过；数值、错键、shape/dtype 单测 skipped，BLOCKED。 |
| S7 channel projection/adapters | 原 `unet_2d.py:223-261` 硬编码 13 层且身份初始化使用 `.data`，只适配某固定 U-Net 配置。 | 通道由 `config.block_out_channels` 和 down/mid/up 模块推导（patched 223-250）；ModuleList 注册，identity 在 no_grad 下按实际 device/dtype 初始化；forward 检查插入数（361-364）。mid projection 使用模型配置通道并拒绝不一致（trainer 533-540）。 | 动态配置、前向、identity、state load/save 测试存在但 skipped，BLOCKED。 |

## 额外审计发现

- 原 merge 入口覆盖函数传入的 origin_path（`source/original/merge.py:25-30`）、`zip` 静默截断且只给单组固定权重（50-52）；补丁尊重参数、检查权重长度/维度/有限性，保留原始权重和为 0.9 的设定，不擅自归一化。
- 论文 CIFAR 设置与 LSUN shell 不可混淆：论文每个 DeMe 分支 20k updates；LSUN shell 写 200,000 updates（`source/original/lsun_church_deme.sh:1-14`），是论文设置的 10 倍。
- 本轮没有训练数据、预训练模型或评测 NPZ，所以没有任何真实 trainable 参数数值、梯度张量、参数变化、loss 或 checkpoint 日志。

## 必须后续复核

取得 Python 3.9 / torch 2.0 CUDA 11.8 / Accelerate 0.33 的独立环境后，先跑 CPU torch 合同测试，再由获授权 GPU 执行 5–20 updates。S1/S2 要以 optimizer update 日志检查停止计数；S3 要保存并重载对比模型、优化器、scheduler、EMA 以及 global_step；S4/S5 要输出真实参数差异及 teacher/student 梯度证据；S6/S7 要运行已有 skipped 单测。未完成前禁止把本补丁标成完整复现通过。
