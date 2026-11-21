# Pooled 80K 训练证据

## 结果

唯一一条正式 Pooled DeMe-objective 训练已完成 **80,000 次 optimizer update**，seed `20261110`。训练时段为 `2026-11-10 07:20:04Z` 至 `2026-11-10 16:48:14Z`，墙钟耗时约 **9 小时 28 分 10 秒**（`/usr/bin/time real=34,089.30s`）。日志中 80,000 条更新记录的总损失及 consistency loss 均为有限值。

最终 EMA 权重：

`../runs/pooled80k/output/checkpoint-80000/unet_ema_lora/diffusion_pytorch_model.bin`

SHA256：`becf1dd5774a99fa039132067f6f546ed38473e5ef752b066eb5cdcb1ae94dfa`

同一 `checkpoint-80000` 还保留 `optimizer.bin`、`scheduler.bin`、`custom_checkpoint_0.pkl`、`random_states_0.pkl` 和训练模型状态，可恢复完整训练状态。

## 初始化与训练参数

- 获准设备：Tesla V100-SXM2-32GB，UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。开始时空闲 4,955 MiB；任务使用期间没有切换设备或终止其他进程。
- EMA 基座：P10 VainF EMA，SHA256 `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`。
- Student 从基座全新初始化；不加载任何 DeMe 专家权重。Teacher 同基座初始化并冻结。
- 完整 U-Net 加 9 个 identity-initialized Projection，共 `36,237,827` 个可训练参数。
- FP32；microbatch 16；梯度累积 4；名义 effective batch 64；AdamW `betas=(0.95,0.999)`、weight decay `1e-6`、epsilon `1e-8`；LR `2e-4`；一条 80K cosine scheduler、warmup 500。
- 目标为 noise-prediction MSE + 冻结 Teacher consistency MSE，沿用 P10 权重及实现。
- seed `20261110`；CIFAR 数据和 transform 与 P10 相同。

正式入口为 [`../scripts/run_pooled_80k.sh`](../scripts/run_pooled_80k.sh)，真实命令在 [`../runs/pooled80k/command.txt`](../runs/pooled80k/command.txt)，配置在 [`../runs/pooled80k/run_config.txt`](../runs/pooled80k/run_config.txt)。`--smoke_test` 仅跳过训练期间的样本预览生成；trainer 中它不改变训练步数或损失。

训练源码 SHA256：`f74c72fcc270537d2cd494765bdf29f06f286205582cfafdb7da9f8e12cb1e20`。完整源码、数据、模型、reference 及 P11 sampler 哈希见 [`../runs/pooled80k/source_sha256.txt`](../runs/pooled80k/source_sha256.txt)。

## Timestep 抽样与有效 batch 细节

预检 10,000 次抽样观察到四区间频数 `[2495,2488,2501,2516]`，global 比例 `0.3977`，局部越界 0 次。正式训练可解析的 pooled draw 记录为 319,694 次：四区间 `[79694,79793,80116,80091]`，global 比例约 `0.4006`。

实际 DataLoader 每 epoch 有 3,125 个 microbatch，不能被梯度累积 4 整除。日志显示 79,898 次 optimizer update 累积 4 个 microbatch；另有 102 次 epoch 末 update 只累积 1 个 microbatch。因此 effective batch 64 是常规更新的名义配置，实际有 102 个较小的 epoch-tail 更新。由此实际前向图像数比 `80,000×64` 少 4,896 张（约 0.096%）。P10 四支使用同一 DataLoader 与 accumulation 结构；按同一循环算术推算，各 20K 轨迹合计约有 100 个尾部更新，累计图像数与 Pooled 估算相差 96 张。这个 P10 数是由其配置和循环结构推算，历史日志没有逐 microbatch 计数可直接核对。差异很小，但须保留为实现细节。

## 更新与资源证据

- 最终更新记录：step `80000`，loss `0.01311648`，consistency loss `0.00016744`。
- trainer 记录峰值 CUDA allocated `1,994,051,584` bytes（约 1,901 MiB），reserved `2,181,038,080` bytes（约 2,080 MiB）。
- 训练开始与结束 GPU 快照：[`../runs/pooled80k/gpu_before.csv`](../runs/pooled80k/gpu_before.csv)、[`../runs/pooled80k/gpu_after.csv`](../runs/pooled80k/gpu_after.csv)。完整逐步日志：[`../runs/pooled80k/train.log`](../runs/pooled80k/train.log)。
- 训练状态和最终权重 hash：[`../runs/pooled80k/status.txt`](../runs/pooled80k/status.txt)。
- 必要预检与两步保存/恢复：[`../runs/preflight.json`](../runs/preflight.json)、[`../runs/preflight_train/status.txt`](../runs/preflight_train/status.txt)、[`../runs/preflight_train/train.log`](../runs/preflight_train/train.log)、[`../runs/preflight_resume/train.log`](../runs/preflight_resume/train.log)。identity Projection 前向误差为 0；Teacher 冻结；Student 主干和 Projection 均收到梯度。

检查点每 1,000 更新保存一次。实际运行保留了全部 checkpoint 目录，虽然命令配置了 `checkpoints_total_limit=2`；未在训练过程中删除任何恢复点。训练完成后工作卷仍有充足空间。
