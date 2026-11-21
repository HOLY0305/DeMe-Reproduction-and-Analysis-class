# Baseline 之后的科研问题与最小验证

## 当前证据能说明什么

Full DeMe 的 38 个 fine 候选搜索中，`[0,.25,.25,.25]` 的 5K FID 最低；随后独立 50K 评估为 9.237117，对比 Equal `[.25,.25,.25,.25]` 的 9.640909。它是一个值得检查的单轨迹现象，但选择时同时把 B0 置零并将总 Task Vector 强度从 1 改成 0.75。单次训练、在 55 条 5K 候选记录中挑选一个点，不能证明 B0 有害，也不能支持训练分支间应如何分配更新。

## 研究方向判断

优先问题：**观测到的 merge FID 改善到底来自 Task Vector 总强度变小、分支组合改变，还是 B0 的特异影响？能否用低成本验证分支交互/合并效用？**

这是目前最有信息量的后续问题，因为它直接检验已有真实提升的机制，而且可复用四支 checkpoint，不需新训练。现在还没有足够证据提出一套新算法或声称已具投稿级创新。

DeMe 原论文已经做了：Task Vector 的加权搜索；CIFAR 两个 Task Vector 张成平面上的 diffusion training-loss landscape；并讨论不同 timestep 的 Task Vector 幅度。因此“再做系数搜索”“计算 pairwise cosine”或展示一个局部曲面都不能直接作为新颖性。候选贡献若要超出 DeMe，需要证明一种预先定义、低成本的 merged-model utility / interaction 指标，能在 held-out 情况下预测实际 FID 候选优劣，并相对 DeMe 的 5K-per-candidate 搜索减少生成成本。

相邻方法显示了重叠边界：Diffusion Soup 研究不同数据分片微调扩散模型的 weight averaging；SSR-Merge 研究 diffusion LoRA 子空间中的干扰规避；2026 年的 output-space projection 工作以校准输出预测合并权重，广义 model-merging 工作也在讨论系数搜索的限制。这些不等于 DeMe 的全参数 timestep task-vector 设定，但说明“把低成本信号用于合并”本身已有近邻。新贡献需明确针对 DeMe 的 timestep 分支及 FID/denoising 关系，而不能只换一个名称。[Diffusion Soup](https://arxiv.org/abs/2406.08431) · [SSR-Merge](https://arxiv.org/abs/2606.10617) · [Model Merging by Output-Space Projection](https://arxiv.org/abs/2605.29101) · [A Broader Look at Model Merging](https://arxiv.org/abs/2610.07990) · [DeMe 的系数搜索与 Task Vector 分析](https://arxiv.org/html/2410.06664v2)

本轮按 ARIS `research-lit` / `novelty-check` 的聚焦要求查看了论文、补充材料、官方仓库和上述近期 primary sources；项目内 `papers/` 与 `literature/` 均不存在本地 PDF 文献库。因此新颖性判断是有边界的初筛，不是完整系统综述或 novelty certification。

## 下一项最小实验：固定总系数强度的 merge 对照

### 目的

在现有四支 checkpoint 上区分：

- **Scale hypothesis**：uniform 缩小 Task Vector 总幅度已足以改善 FID；
- **Composition hypothesis**：在相同总系数和下，非均匀组合/排除某个分支能进一步改善 FID；
- **B0-specific hypothesis**：B0 的作用区别于一般的“少一个分支再放大其余分支”。

### 候选和对照

全部使用相同 pretrained base、同一四支 EMA checkpoint、原始 Task Vector 公式、固定 DDIM/FID/reference；每个候选 5K images 做方向性筛查。Equal 与 Selected 的 5K 文件和分数已经存在，直接复用。

| 合并向量 | 系数和 | 状态 | 主要对比 |
|---|---:|---|---|
| Equal `[.25,.25,.25,.25]` | 1.00 | 已有 | 基准 |
| Scale-matched `[.1875,.1875,.1875,.1875]` | 0.75 | 缺失 | 与 Equal 对照整体幅度 |
| B0-off `[0,1/3,1/3,1/3]` | 1.00 | 缺失 | 固定总和下比较 B0-off 重分配与 Equal |
| B1-off `[1/3,0,1/3,1/3]` | 1.00 | 缺失 | 判断任意删支是否类似改善 |
| B2-off `[1/3,1/3,0,1/3]` | 1.00 | 缺失 | 同上 |
| B3-off `[1/3,1/3,1/3,0]` | 1.00 | 缺失 | 同上 |
| Selected `[0,.25,.25,.25]` | 0.75 | 已有 5K 与独立 50K | 与 Scale-matched 比较固定总和下的构成差异 |

最小新增工作是 5 个 5K merge 评估（一个尺度对照加四个 leave-one-branch-out），不训练分支。四个 leave-one-out 使得“B0 独特”可以与“任何分支删去后再归一化”区分；只评估 B0-off 不足以支持分支特异结论。已有 evaluator 在每个候选的每个 batch 都用 `seed + batch_index` 重新初始化 generator，因此同一候选网格下图像索引对应相同初始 Gaussian latent，可用配对 bootstrap 比较固定模型的采样差异；生成逻辑见 [`evaluate_and_merge.py`](../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py#L187)。下一轮应继续固定这套规则并记录 seed 和批次映射。该 bootstrap 仍不覆盖训练随机性。

### 判断标准和后续

1. 先按相同系数和比较 Equal 对 B0/B1/B2/B3-off；同时比较 Equal 对 Scale-matched，判断总强度效应是否可见。
2. 如果 B0-off 优势大于采样 bootstrap 区间，且不被其他 leave-one-out 同样复现，再用独立 latent bank 对 B0-off 与最强 matched control 做 50K 确认。单次 5K 微小差值不作收益结论。
3. 如果 scale-matched 复现大部分改善，优先研究全局 Task Vector norm/scale 校准，而非分配训练预算。
4. 如果 B0-off 的优势可由不同删支普遍复现，当前证据支持的是一般 merge 强度/稀疏组合效应，不是 B0 特性。
5. 只有在固定合并向量和下出现可重复的分支差异后，才值得测试低成本指标：held-out timestep-resolved denoising loss 和 pairwise Task Vector cross terms。先检验它们是否能预测未参与构造的 merge FID 排名，再讨论算法。

新实验产物建议写入 `DEME_REPRO_CLOSURE_20261104/merge_control_5k/`，保留输入权重 SHA、初始 latent bank、候选权重、图像、FID 和 bootstrap 结果。若该小实验没有稳定分支特异效应，就停止围绕 B0=0 构造机制，不追加在线训练预算分配实验。
