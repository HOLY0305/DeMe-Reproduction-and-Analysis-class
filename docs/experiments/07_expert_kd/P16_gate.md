# 固定分段专家机制诊断

## 固定输入

- CIFAR-10 test split：10,000 张本地 RGB 32×32 图像；数据集 manifest SHA256 `36cfb59c4edb1ff7642fa47914354ec4f31c8144742c34dbbea7079a5fd9762a`。
- 使用 `torch.Generator().manual_seed(20261118)` 对 10,000 项做 `randperm`，取前 512 个索引，保存于 [`data/gate_diagnostic.json`](data/gate_diagnostic.json)。索引 Tensor 字节 SHA256：`42748b1148a2d29d4f6f27bbdd98b60a3d60d28d71ad8ad3f8f31ddb18f24c37`；512 图像均记录文件名与文件 SHA256。
- 按选取顺序每 128 张划入一个 timestep bin。每个图像独立采样一个 timestep，generator seed `20261119`；每张图像再生成两个独立 FP32 噪声实例，generator seed `20261120`，共 1,024 个 `(x0,t,epsilon)` 对。
- timestep Tensor 字节 SHA256：`83e2611eb53431420eedbb074fbf5115cec04980d1b94e3dfcb371d09fb4b062`；epsilon Tensor 字节 SHA256：`06e932199b35b392700f1b8ffdb0da3545d8a1067d25c1fc3d0ac770361752d5`。
- 图像预处理复用 P10 的 Resize(32, bilinear)、RandomCrop(32)、ToTensor 和 Normalize([0.5],[0.5])。噪声日程使用 P10 实际的 1,000-step linear beta、epsilon prediction；`DDPMScheduler.add_noise` 生成相同 `x_t`。诊断使用 FP32、batch 16、无梯度。

## 按 bin 结果

每项 MSE 都在该 bin 的 256 个 noisy samples 上按像素均值计算。`relative_gain=(student_mse-expert_mse)/student_mse`。

| Bin | t 范围 | t 实际 min–max | Student epsilon MSE | Teacher epsilon MSE | relative gain | 分歧 MSE | active |
|---|---:|---:|---:|---:|---:|---:|---|
| B0 | `[0,250)` | 0–249 | 0.0943981275 | 0.0945620694 | −0.00173671 (−0.174%) | 4.75899238e−4 | 否 |
| B1 | `[250,500)` | 252–498 | 0.0180271525 | 0.0178943265 | 0.00736811 (0.737%) | 1.37555012e−4 | 否 |
| B2 | `[500,750)` | 500–747 | 0.00335592735 | 0.00335422095 | 0.000508474 (0.0508%) | 9.34789173e−6 | 否 |
| B3 | `[750,1000)` | 751–997 | 0.000167721382 | 0.000159836127 | 0.0470140 (4.701%) | 4.97687780e−6 | 是 |

四组各有 128 张唯一图像、256 个噪声样本；所有指标有限，Teacher state 未改变。三个 bin 的分歧均高于 `1e-10`，但其 relative gain 未达到 `0.01`。B3 满足 `relative_gain >= 0.01` 且分歧门槛，因此固定 `active_bins=[3]`。

## 预注册判定

预注册要求至少两个 active bins，且 active bins 的 relative gain 平均至少 `0.01`。实际 active 数为 **1**，所以即使 B3 单独 gain 为 4.701%，整体仍为 **FAIL**。active bins 的平均 gain 为 0.0470140；失败原因是活跃区间数量不足。

- 决策：[`data/gate_decision.json`](data/gate_decision.json)
- Gate SHA256：`ec51608f41416a91629b133977f3f7977fdc01651783c4c7ea0730b69b86193c`
- 完整逐 noisy sample 指标、索引、t、噪声与模型前向审计：[`data/gate_diagnostic.json`](data/gate_diagnostic.json)
- 原始运行路径：`deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118/runs/gate/`

按任务书，gate FAIL 后停止；不开展 A/B 训练，也不运行 P16 FID。
