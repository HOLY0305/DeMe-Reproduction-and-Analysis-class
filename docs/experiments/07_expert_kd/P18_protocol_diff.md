# 01｜P10 与 P17 训练协议差异矩阵

## 审计结论

P17 A 与 B 使用相同 Student 初始化、训练输入事件、优化器、学习率、噪声 scheduler 与 2,000-update 预算；B 唯一新增训练目标是固定 0.25 的四专家输出 KD。A/B 的差值 −0.151467 FID 是 B 相对 A 的减损。两者共同相对 P11 退化，无法由 A/B 对照分辨 EMA、Teacher consistency、timestep 分布、裁剪、起点或 LR 的单项因果作用。

| 维度 | P10 原始四专家 | P17 合并后继续训练 | 可能影响与排除情况 |
|---|---|---|---|
| 权重起点与合并状态 | 每支从 P10 EMA base 独立起步；四个 timestep 区间各自训练 20,000 updates。 | A/B 均从完全相同的 P11 EMA-DeMe s=0.5 合并 Student 起步；A/B 初始 state digest 相同。 | 起点与优化历史不同；该实验不隔离此项。 |
| 目标与 Teacher | epsilon MSE + 冻结 EMA-base Teacher 的输出一致性 MSE；源码直接求和。 | A=epsilon MSE；B=epsilon MSE + 0.25×四个 P10 专家按 timestep 路由的输出 MSE。 | A/B 只差 B 的专家 KD；P10 与 P17 同时改变 Teacher 类型和损失系数。 |
| Teacher 梯度/模式 | P10 base Teacher `requires_grad=False` 且 eval。 | B 的四个 P10 EMA 专家 frozen/eval；A 没有 Teacher。 | 状态已由源码及本轮严格加载核实；其因果影响未隔离。 |
| 参数 EMA 与评价 endpoint | P10 启用 `EMAModel` 并每次同步 optimizer update；分支 final checkpoint 保存 EMA 参数。 | P17 不创建 EMA shadow；final checkpoint 和 P50 均为 raw Student。 | 共同差异之一；没有 raw/EMA 配对 FID 受控对照。 |
| timestep 分布 | 每 step 按 0.4 概率抽全局 t，否则在当前 250-step branch 区间抽样；批内以互补 timestep 配对。 | 每个固定 microbatch 独立从 [0,1000) 均匀抽 t；每个样本配独立 epsilon。 | 目标噪声分布不同；未做只改变分布的训练对照。 |
| 梯度裁剪 | optimizer update 前执行 global norm clip=1.0。 | P17 update loop 无 gradient clipping。 | 共同差异之一；日志没有 gradient_norm，不能回推裁剪前梯度。 |
| Optimizer state 与参数 | 各分支从 base 权重开启新的 AdamW state；全 U-Net 与 Projection 可训练。 | 从合并 Student 开启新的 AdamW state；同样训练 36,237,827 个参数、9 个 Projection。 | 两者都是新 optimizer；不同之处在于继续起点/没有 P10 动量沿用。 |
| Optimizer/LR | AdamW β=(0.95,0.999), eps=1e-8, wd=1e-6；LR=2e-4 cosine，warmup 500。 | AdamW 参数其余相同；LR=2e-5 cosine，warmup 100，总更新 2,000。 | 学习率与 schedule 不同；同样未单独消融。 |
| 训练预算与批量 | 每 expert 20,000 updates；microbatch16×accumulation4，有效 batch64。 | A/B 各 2,000 updates；microbatch16×accumulation4，有效 batch64；每组 8,000 microbatch / 128,000 样本调用。 | 预算、目标分布与 endpoint 一起改变；不是等更新次数比较。 |
| 数据与归一化 | 相同 CIFAR-10 train PNG 来源；Resize32、RandomCrop32（同尺寸 no-op）、不翻转、ToTensor 与 Normalize([0.5],[0.5])。 | 同一固定 P10 train PNG cache；直接 uint8→float/255→[-1,1]；A/B 事件输入 hash 完全相同。 | 像素/归一化语义一致；训练抽样顺序固定方式不同。 |
| 数值精度与噪声调度 | FP32；1000 step linear DDPM、epsilon。 | FP32；1000 step beta=[0.0001,0.02] linear DDPM、epsilon。 | 预注册配置显示相同主要噪声参数；Held-out 和 P17 输入事件会另记录 scheduler。 |
| 评价模型与采样器 | P11 s=0.5 model；P50 leading DDIM 50-step、eta=0、同 reference 与噪声 bank。 | A/B raw Student；同 root scheduler/reference/timestep 列表、同 3,125 个 P50 noise hashes。 | 历史 FID 评价协议元数据一致；固定加载入口探针单独见 02 报告。 |

## 事实核对

- P10 已登记执行配置 SHA256：`8bfb5f9291efe004cf7abab9bd6fd4f1faeae5ea53f98dc04525daa3e07f6d2c`；训练启动脚本实际传入 `--use_ema --add_lora_layer --full_unet_finetune`，LR 与 timestep 区间参数见源码行号登记。
- P17 A/B 输入 manifest SHA256：`94a11adc21240c77e5c6b04ea5346b478c7d8b11eb2322e4a5417dfa6a459951`；其数据集 manifest SHA256 为 `595712979f9162fda38f9951011e4aa0f2cd868b663686bfbbe1eba9f618684c`，数据目录为 CIFAR-10 train。
- P17 A/B 记录的共同初始 state digest：`e9813c5e8519de754b6a29156f65e4f5442b3afe854974908b425809ef74cca9`；两条 8,000 条 event hash 序列已按顺序逐条相等，aggregate=`423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743`。
- P17 final 是原始 Student；不存在训练 EMA shadow。日志不含 gradient_norm 字段，不能从损失或 FID 反推梯度裁剪前范数。
- `evidence/source_line_refs.json` 给出可信 P10/P11/P17 源码 SHA256 与行号；本报告将源码差异作为配置事实，不当作因果证据。

## 因果边界

这些机制在 P10→P17 同时改变，且 P11 初始参数本身是 P10 EMA experts 的加权合并结果。现有 A/B 只测试了同一起点和预算下增加专家 KD 的边际差值；它不能识别 P17 相对 P11 的共同退化由哪项差异导致。
