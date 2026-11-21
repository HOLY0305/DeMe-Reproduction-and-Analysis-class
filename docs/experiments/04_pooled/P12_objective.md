# P12 Pooled DeMe-objective Fine-tuning 训练契约

## 实验目的

比较同一 VainF EMA 基座上，一个共享 Student 的 80K 连续微调与 P10 四个各 20K 的 DeMe 专家训练。Pooled 保留 DeMe 的噪声预测 MSE 与冻结 Teacher consistency MSE，只去掉四份独立 Student、固定分支专训和最后的 Task Vector 合并。

本实验不是新算法，也不是纯 DDPM MSE 微调。它控制总 optimizer-update 数和目标组成，用来判断四专家分解与合并是否比同预算的共享微调增加收益。

## 资产锁定

| 资产 | 固定来源 | SHA256 / 身份 |
|---|---|---|
| EMA base | `DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base` | U-Net `.bin` `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9` |
| DeMe Equal | P10 `evaluation/ema_deme_equal_p50/merge_equal/diffusion_pytorch_model.bin` | `6d2029a1893c694d1a46e19548cf636a576dda27b2f64122766afcfe780d91b1` |
| DeMe scale 0.5 | P11 `runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin` | `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2` |
| FID reference | 固定 CIFAR-10 train 50K stats | `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043` |
| P100 corrected sampler | P11 `scripts/run_p11_sampling.py` | P11 源码 SHA 记录于训练 `source_sha256.txt` 和每个评估 JSON |

P10 四专家 checkpoint 已由 P10 manifest 标记为各 20,000 updates 完成。本实验从上表 EMA base 全新初始化，不读取 P10 专家权重，也不继承任一分支的 optimizer state。

## 模型、损失与 EMA

- 一个 Student：EMA base 完整 CIFAR-10 U-Net，加同一实现的 9 个 identity-initialized Channel-wise Projection。
- 全部 `36,237,827` 个 Student 参数可训练，其中 Projection 为 491,520 个参数；FP32。
- 一个 Teacher：同一 EMA base，`requires_grad=False`，只在 consistency loss 前向中使用。
- 每个 microbatch 的目标仍是 `noise-prediction MSE + teacher consistency MSE`，系数均为 1，沿用 P10 trainer 的真实实现 `loss + kd_loss`。
- EMA 维护整个 Student 参数集合。正式评价固定使用 update 80,000 保存的 `unet_ema_lora/diffusion_pytorch_model.bin`，与 P10 分支评价一致。

## Pooled timestep 抽样的实际实现

每个 microbatch（16 张图）执行：

1. 用训练 seed 控制的 Python RNG 等概率选择 B0–B3 的一个 250-step 区间。
2. 再按 `p=0.4` 选择全局分支 `[0,1000)`，否则从刚选择的局部区间抽样。
3. 和 P10 一样，先生成 `batch_size // 2 + 1` 个 timestep，再通过对称映射组成完整 batch。全局镜像为 `999-t`，局部镜像为 `low+high-1-t`。
4. 同一 microbatch 的所有图像共享抽样模式和区间选择，但拥有各自的对称 timestep 样本。4 个 gradient-accumulation microbatch 可独立选择区间。

各 timestep 的边际概率在期望上均匀：全局项给每个 timestep `0.4/1000=0.0004`；局部项给所选区间内每个 timestep `0.6×0.25/250=0.0006`；合计 `0.001`。这与直接每张图从 `[0,1000)` 均匀抽样有相同的一阶边际分布，但不是相同的随机过程：Pooled 在 microbatch 层面相关地共享 global/local 与区间选择，而逐图 uniform 没有这种相关性。

相对 DeMe，关键不同是同一模型按 pooled 分布训练，而非四个 Student 各自固定一个区间。四个 DeMe expert 的局部训练混合后也具有上述 timestep 边际；但两种方法的模型参数共享方式、microbatch 梯度构成、优化器状态和 scheduler 轨迹不同。

## 更新预算与优化轨迹限制

| 设置 | Pooled | P10 DeMe |
|---|---:|---:|
| Student 数 | 1 | 4 |
| 每 Student updates | 80,000 | 20,000 |
| 总参数更新预算 | 80,000 次模型 optimizer updates | 4×20,000 次模型 optimizer updates |
| Effective batch | 64（16×4 accumulation） | 64（16×4 accumulation）|
| 学习率 | `2e-4` | `2e-4` |
| Scheduler | 一条连续 80K cosine，warmup 500 | 四条独立 20K cosine，warmup 各 500 |
| Optimizer moments | 单一连续 AdamW state | 每分支独立 AdamW state |
| 最终合并 | 无 | 四个 Task Vector 等权合并 |

因此这是总有效 optimizer-update 次数与 batch 匹配，不是完整优化器轨迹等价。80K cosine 不能与四条各 20K cosine 完全匹配；共享 AdamW moments 也不等价于四套独立 moments。结果用于方法级预算对照，不应将这些差异隐藏或解释成单一的梯度统计量。

## 固定超参数与随机性

- 数据：P10 同一 CIFAR-10 train ImageFolder 和 transform；`num_workers=0`。
- Seed：正式 run `20261110`，固定 Python/NumPy/Torch/DataLoader seed。
- Optimizer：AdamW，`betas=(0.95,0.999)`、`weight_decay=1e-6`、`eps=1e-8`。
- FP32、microbatch 16、gradient accumulation 4、effective batch 64。
- cosine scheduler 作用于全部 80,000 updates，warmup 500。
- 每 1,000 updates 保存 Accelerate 全状态，最多保留最近两个；状态包括模型、optimizer、scheduler、DataLoader sampler、RNG 和 EMA。中断后从 latest 恢复。
- 不评估中间 checkpoint，不从训练轨迹里挑 FID 最好值。正式评价只用 update 80,000 EMA 参数。

## 代码差异与入口

训练 overlay [`../scripts/train_pooled_deme.py`](../scripts/train_pooled_deme.py) 从 P10 实际训练器复制，只增加 `--pooled_timestep_sampling` 及对应的 pooled bin 抽样/日志字段。P10 原 trainer 和历史结果未修改。具体差异可用 P10 固定源码与 P12 overlay 对照；文件 SHA 与运行配置写入 `runs/pooled80k/source_sha256.txt`。

正式入口：[`../scripts/run_pooled_80k.sh`](../scripts/run_pooled_80k.sh)。必要预检入口：[`../scripts/preflight_pooled.py`](../scripts/preflight_pooled.py) 与 [`../scripts/run_preflight_train.sh`](../scripts/run_preflight_train.sh)。P50 和 P100 corrected 共用 P11 `corrected_p100_images` 更新逻辑的评价入口：[`../scripts/evaluate_pooled_50k.py`](../scripts/evaluate_pooled_50k.py)。
