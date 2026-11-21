# DeMe CIFAR-10 本地 Baseline 最终记录

## 结果摘要

| 模型 | 更新/权重 | FID-50K | 相对 raw DDPM | 评估身份 |
|---|---|---:|---:|---|
| Raw Google DDPM | 未训练；快照 `267b167dc01f0e4e61923ea244e8b988f84deb80` | **13.363528** | — | 同一本地固定评估协议 |
| Adapter-only DeMe | 4 支×20K；冻结 U-Net，仅 491,520 个 projection 参数可训练 | **10.487937** | −2.875590 | 历史变体；并非 full-finetune |
| Full DeMe，Equal | 4 支×20K；每支完整 U-Net + projection 更新；`[.25,.25,.25,.25]` | **9.640909** | −3.722618 | 全参数训练，等权 merge |
| Full DeMe，Search-selected | 同上；`[0,.25,.25,.25]` | **9.237117** | −4.126411（−30.88%） | 55 条 5K 候选记录中筛选后，独立 50K 评估 |

搜索后 full DeMe 比等权低 **0.403793 FID（等权分数的 4.19%）**；比历史 adapter-only 低 **1.250821 FID（11.93%）**。这些是固定本地协议、单个训练轨迹的点估计，不是不同训练随机种子间的方差或统计显著性结论。

## 训练与权重记录

正式 full run 在获准 Tesla V100 UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b` 上完成。Branch 0–3 分别覆盖 `[0,250)`、`[250,500)`、`[500,750)`、`[750,1000)`；每支 20,000 有效 optimizer updates，seed `20261028`，从同一预训练模型初始化。总训练墙钟约 **9.2047 GPU 小时**。

Full run 配置：有效 batch 64（FP32 micro-batch 16 × accumulation 4）、LR `2e-4`、`p=0.4`、consistency loss、EMA、cosine LR scheduler 与 500 warmup。cosine/500 warmup 为实际训练配置（官方 trainer 默认项）；论文正文没有明确指定 scheduler。全模型实际参数 36,237,827，projection 491,520。每支状态、checkpoint SHA、配置见 [`run_config.txt`](../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/run_config.txt)、`branch_00/status.txt` 至 `branch_03/status.txt`。

| Branch | Updates | Checkpoint SHA-256 |
|---:|---:|---|
| 0 | 20,000 | `51b53ba425fb349cda5efd11c9f07eca2fbb4103b82e7e6f507446ae94687727` |
| 1 | 20,000 | `0aedc86bee8c63e47116b6177004c9960ab8d3338c46b986a19f808b5fd1dc2b` |
| 2 | 20,000 | `409962a73069b0a9ef4c8c8a2893af1c45d513218248c156cb3e8a53634a8f59` |
| 3 | 20,000 | `8d6ddbaa49625b906ddc557133ecac503ad7d4eff46f44e6559b46c2638a21e3` |

## 评估协议和原始结果

Raw、Adapter-only 与 Full 使用 CIFAR-10 train 50K reference、50K 生成图像、50-step DDIM、seed `20261024`、`pytorch-fid==0.3.0` / InceptionV3 pool3 2048D。本地 reference stats 为 [`cifar10_train_pytorch_fid_v030.npz`](../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz)。raw DDPM 同一批图像改用公开 DeMe CIFAR stats 重算，FID 仅增加 0.003054；故 reference stats 选择已测得的影响很小。论文 reference 的来源和 feature preprocessing 仍未完全公开，不能宣称与论文严格同协议。

- Raw DDPM 结果/50K PNG：[`raw_ddpm_control_50k/result.json`](../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/raw_ddpm_control_50k/result.json)、`raw_ddpm_control_50k/samples_50k/`。
- Adapter-only FID 与 merge：[`final_fid.json`](../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/final_fid.json)、`final_merge/`、`final_samples_50k/`。
- Full Equal FID、merge SHA、样本路径：[`final_fid.json`](../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/evaluation/final_fid.json)、`final_merge/`、`final_samples_50k/`。
- Full Search-selected FID、merge SHA、样本路径：[`final_fid_refined.json`](../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/evaluation/final_fid_refined.json)、`final_merge_refined/`、`final_samples_50k_refined/`。
- Search rows and 5K samples: [`fine_refinement_summary.json`](../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/evaluation/fine_refinement_summary.json) and `evaluation/search/`.

合并均使用原方法公式

`theta_merged = theta_0 + Σ_i w_i (theta_i − theta_0)`

等权系数和为 1；search-selected 系数和为 0.75。Task Vector 合并最大绝对误差约 `4.77e-7`。系数搜索先测 17 个 coarse 点，再记录 38 个 fine 候选；搜索用 seed `20261023`、每候选 5K，最后对选中向量用独立样本 seed `20261024` 评估 50K。论文也报告 variable-step grid search、每候选 5K 和最终 FID-50K，但没有发布 CIFAR 的确切 grid 范围；本地网格属于可复核实现，不冒称与论文系数搜索相同。

## Search-selected 系数的边界解释

候选 `[0,.25,.25,.25]` 的 FID 为 9.237117，但不能由此断言 Branch 0 产生负干扰。相对 Equal `[.25,.25,.25,.25]`，它同时：

1. 移除了 B0；
2. 把 Task Vector 总系数和从 1 降到 0.75。

搜索里存在 B0=0、系数和为 1 的若干非均匀点，但没有精确的 `[0,1/3,1/3,1/3]`；也没有 `[.1875,.1875,.1875,.1875]` 这个总和 0.75 的均匀方向对照。故现有结果不能拆开判断“排除 B0”与“整体减弱 Task Vector”的贡献，也不能说明别的训练 seed 下 B0 应被移除。下一步最小对照见 [03_RESEARCH_NEXT_STEP.md](03_RESEARCH_NEXT_STEP.md)。

## 历史 Adapter-only 的因果限制

Adapter-only 与 full run 都是四支 20K、batch 64、LR `2e-4`、`p=0.4`，但 Adapter-only 冻结 U-Net，仅 491,520 projection 参数参与更新；它采用 constant LR、无 warmup，且没有显式训练 seed 记录。Full run 更新 36,237,827 个参数并使用 cosine/500 warmup、seed `20261028`。因此 FID 10.487937 与 9.237117 的差异不能单独归因为“全参数更新”。

## 复现身份

该结果是**可信、可复查的固定 CIFAR patch Full-finetuning DeMe Baseline**。方法核心、四分支训练、全 U-Net 更新、EMA/恢复、任务向量合并和 50K FID 均有真实产物。CIFAR Projection 配置/36.80M 参数差异以及论文 FID reference provenance 未能从公开材料确认； raw FID 13.36 对 4.42 的差距没有定位根因。报告不得写成严格无差异复现。
