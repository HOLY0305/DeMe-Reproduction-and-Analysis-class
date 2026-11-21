# DeMe 全参数正式 Baseline 结果

## 训练

获准 V100 `GPU-a413347d-e341-ea31-7b08-2edac0221c5b` 上四个分支均完成 20,000 次有效 optimizer updates：Branch 0 `[0,250)`、Branch 1 `[250,500)`、Branch 2 `[500,750)`、Branch 3 `[750,1000)`。四支 seed 均为 `20261028`，从同一 `google/ddpm-cifar10-32` 快照独立初始化。总训练墙钟时间为 **9.2047 GPU 小时**。

训练使用有效 batch 64（FP32 micro-batch 16 × accumulation 4）、LR `2e-4`、`p=0.4`、Consistency Loss、EMA、cosine schedule / 500 warmup，以及完整 U-Net 和 Channel-wise Projection 参数更新。每支均保留最终 checkpoint 和日志；分支 SHA-256、起止时间与更新数记录于各自 `branch_*/status.txt`。各支峰值 CUDA allocated 为 **1,994,051,584 bytes（1.86 GiB）**，reserved 约 **2.03 GiB**。

## 合并与质量评估

原粗网格评估选择等权 `[0.25,0.25,0.25,0.25]`，5K FID 为 `14.291227`；相同 50-step DDIM、seed `20261024`、固定 CIFAR-10 train reference stats 上，等权 50K FID 为 **9.640909**。修正局部候选网格漏掉中心点的问题后，补评估 38 个 5K 候选，胜出权重为 `[0,0.25,0.25,0.25]`（5K FID `13.785256`），并用相同设置但独立 50K 生成进行确认，得到本轮搜索后 FID **9.237117**。它比等权 FID 低 `0.403793`（4.19%）。局部胜出权重的 50K 结果、50,000 张 PNG、merge SHA-256、reference 来源及合并公式误差记录在 `evaluation/final_fid_refined.json`；等权结果仍在 `evaluation/final_fid.json`。两个 merge 的 Task Vector 公式最大绝对误差均为 `4.77e-7`。

该 refined 分数是在 38 个额外 5K 候选中选点后再以独立 50K 样本评估，因此是经过候选筛选的模型结果；应与原始等权 FID 并列报告，不能把 5K 搜索最优值当作最终质量分数，也不能将单个 50K 结果解释为训练随机种子间的不确定性。

## 与其他结果比较

- 本地 raw DDPM FID-50K `13.363528`；全参数 DeMe 等权分数 `9.640909`，局部搜索后分数 `9.237117`，分别低 `3.722618` 和 `4.126411`。
- 历史 adapter-only DeMe `10.487937`；局部搜索后全参数分数低 `1.250821`（11.93%）。但训练范围不同（36.24M vs 491,520 参数）、LR scheduler 不同（cosine/500 warmup vs constant/无 warmup）、历史实验未显式固定 seed；因此不能把差值单独归因于全参数微调。

## 复现边界

当前是固定 CIFAR 补丁上的 DeMe 全参数 Baseline，不是无差异的严格复现。CIFAR U-Net 有 9 个 projection，合计 491,520 个参数；完整模型 36,237,827 参数（36.24M），论文表格报告 36.80M，差异 562,173 参数。固定源码中 13 层投影表含 LSUN 的 512 通道形状，不能直接套到 CIFAR；没有证据支持随意补层。其余已知评估协议使用本地 CIFAR train FID stats、PyTorch-FID 0.3、50K 样本和 50-step DDIM；论文 reference/preprocessing 与合并系数搜索细节未完整公开。原始 50K 结果可复核，但与论文 3.51 不是已证明完全可比的协议。
