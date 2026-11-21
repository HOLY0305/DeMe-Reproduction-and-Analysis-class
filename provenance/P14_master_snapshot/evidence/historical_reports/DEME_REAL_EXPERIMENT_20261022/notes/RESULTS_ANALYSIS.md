# DeMe 真实结果分析

日期：2026-10-22  
范围：四个 5-update 机制分支、原方法合并与 16 样本生成、batch=64 容量校准，以及正在进行的 4×20K 正式 Baseline。正式 FID 尚未产生。

## 四分支短训练

| 分支 | Timestep | 更新数 | 平均 denoising loss（5 点） | 平均 KD loss | 耗时 | PyTorch peak allocated / reserved |
|---|---:|---:|---:|---:|---:|---:|
| 0 | [0,250) | 5 | 0.017333 | 0.000102 | 87.33 s | 620 / 754 MiB |
| 1 | [250,500) | 5 | 0.071990 | 0.000139 | 69.04 s | 620 / 754 MiB |
| 2 | [500,750) | 5 | 0.002125 | 0.000170 | 69.55 s | 620 / 754 MiB |
| 3 | [750,1000) | 5 | 0.000292 | 0.000141 | 71.62 s | 620 / 754 MiB |

每支首步均改变 9/9 trainable tensors 并保存约 145 MB checkpoint。均值只压缩呈现五个强随机的点，不能作收敛或分支质量比较；例如 branch 1 的第 3 步 denoising loss 为 0.305626。完整逐步 loss、KD loss、checkpoint hash 和 GPU log 在各 run 的 JSON/日志中：[branch 0](../runs/smoke_attempt_01/smoke_result.json)、[branch 1](../runs/branches/branch_01-attempt_01/branch_result.json)、[branch 2](../runs/branches/branch_02-attempt_01/branch_result.json)、[branch 3](../runs/branches/branch_03-attempt_01/branch_result.json)。

## 合并与样本

- 四支 task-vector L2 norm：0.318811、0.292987、0.252092、0.215646；每支有 9 个变化 tensor。只有五次更新，范数排序不能解释为 timestep 分支的重要性。
- 固定 DeMe TaskVector.learn_addition 按 theta_0 + sum_i w_i(theta_i - theta_0) 等权合并；参数公式最大绝对误差 2.3841858e-7。
- 50-step DDIM、seed 20261022 成功生成 16 张 32×32 RGB 图；[结果网格](../runs/deme_merge_short_attempt_01/output/samples_grid.png)。系数 0.25×4 仅为机制检查，不是论文网格搜索的最优系数。未计算 FID/KID，也不作质量声明。

## Batch=64 容量校准与资源估算

一次 batch=64、单次有效更新的校准成功，loss=0.093327，墙钟 1:08.50（包含加载与 checkpoint 保存）；训练进度条给出的单步观察约 1.90 s/it。PyTorch peak allocated/reserved 为 3.85/4.34 GiB。共享 V100 起始空闲 4,955 MiB，运行时最少空闲 103 MiB，SMI 峰值使用 32,390 MiB；设备总量 32,768 MiB。空闲余量接近耗尽，长期运行会受其他用户显存变化影响。

DeMe CIFAR-10 参考设置为 4×20K updates，即总计 80,000 updates，batch=64、LR=2e-4、p=0.4。单步校准的 1.90 s/update 和 42.2 GPU 小时只是早期冷启动外推，已由正式训练日志取代；完整实际时间待分支结束后汇总。16 张 50-step DDIM 的单次 2.7 秒只用于采样负载规划。

## 正式 Baseline 在线分析（截至 2026-10-22 22:42 HKT）

| 分支 | 状态 / 有效更新 | denoising loss 均值 | 中位数 | 范围 | 末 100 步均值 | KD loss 均值 | 非有限值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 `[0,250)` | COMPLETE, 20,000 / 20,000 | 0.065150 | 0.081481 | 0.009142–0.133095 | 0.068713 | 0.000259 | 0 |
| 1 `[250,500)` | COMPLETE, 20,000 / 20,000 | 0.020638 | 0.016833 | 0.010845–0.058108 | 0.020032 | 0.000122 | 0 |
| 2 `[500,750)` | RUNNING, 3,457 / 20,000 | — | — | — | — | — | 0 |

Branch 0 于 21:06:27 HKT 完成，进程 wall time 为 1:37:48；Branch 1 于 22:42:17 HKT 完成，wall time 为 1:35:10。两支 20,000 条 loss 均全有限。Branch 0 PyTorch CUDA peak allocated/reserved 为 4,287,144,960 / 4,752,146,432 bytes，最终 adapter 权重 SHA256 `32fce2e96e2cad0c523caef14490eaf54c3a88d49c076ece2563887ff12bc642`；Branch 1 对应峰值为 4,287,177,728 / 4,752,146,432 bytes，权重 SHA256 `3f302cf77256b110cb5b7d2d6df42ef7278102416241f023970291e941834a2c`。两支完整 checkpoint 分别在 `runs/formal_baseline_20261022/branch_00/` 和 `branch_01/`。

Branch 2 已自动启动，截至 22:58 HKT 为 3,457/20,000，`checkpoint-3000` 已保存；启动前获准 GPU 空闲 4,955 MiB。loss 是随机训练 batch 的 denoising 目标，不是生成质量指标。当前尚无正式合并权重、正式样本或 FID/KID 结果。

FID 的 Inception 权重已完整下载并在 CPU 成功加载，文件大小 95,628,359 bytes，SHA256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`；缓存位于 `runs/formal_baseline_20261022/torch_cache/hub/checkpoints/`。

论文报告 CIFAR-10 DeMe 合并后 FID 为 3.51，预训练 DDPM 为 4.42；其附录说明 CIFAR-10 每支 20K、batch64、LR 2e-4、p=0.4，系数用 FID 变步长搜索（搜索每组 5K 张，正式结果 50K 张）。本次正式 FID 尚未产生；完成后按相同 50K 数量与 50-step DDIM 设置对照，并注明数据参考集与实现差异。来源：[论文实验表与附录](https://arxiv.org/html/2410.06664#S8)。

## 方法与科研假设

**机制结论**：短程训练、四支独立 checkpoint、固定 DeMe 合并公式和推理已通。当前最有力的实证主张只到这里。

**主假设 H1（可证伪）**：在总训练、校准、合并权重搜索和最终采样 GPU 秒数完全匹配后，依据 merged-model marginal utility 分配更新时间，能降低独立 CIFAR-10 FID；对照为原始 equal allocation 与 local-loss allocation。若效应在计入校准成本后消失，H1 被否证。

**次假设 H2（可证伪）**：校准集测得的 merged-model utility-per-GPU-second 比 local denoising loss 更准确地预测独立评估集上增加下一段分支训练后的 FID 改变量。用最小 pairwise branch finite-difference 检查交互是否改变分支排序；若排序不稳定，停止使用简单 greedy 分配。

最小消融：所有策略固定 DeMe 四分支、batch/优化器与总 GPU 秒数；equal、local-loss、merged-utility 三臂使用相同 coefficient-search 预算；加一组固定均匀合并系数对照系数再校准，排除收益仅来自调权。校准和最终评估生成种子隔离；正式结论至少用重复训练种子和不确定性区间。若仅做单 seed，应标为探索性结果。

## 下一步

正式 Baseline 正在执行，Branch 0/1 已完成，Branch 2 正在训练。四支完成后，`runs/formal_baseline_20261022/after_training.sh` 会自动启动一次性评估脚本：固定 CIFAR-10 train reference，使用 `pytorch-fid==0.3.0`，每候选 5K 张、50-step DDIM 做两级合并系数搜索，再以独立 seed 生成 50K 图像并计算 FID。候选网格写入 `evaluation_plan.json`；论文未公开 CIFAR 的数值网格，因此本地搜索不会表述为逐点复刻论文。
