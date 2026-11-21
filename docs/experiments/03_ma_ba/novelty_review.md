# MA-BA 初步新颖性与相关工作审查

日期：2026-10-22  
审查范围：DeMe 固定 timestep specialists 的预算分配假设；不重新主张 DeMe 本身的新颖性，不评价训练可行性或实验成效。

## Proposed Method

保留 DeMe 的四个 timestep 分支和 TaskVector 合并，在固定总 GPU 秒数下，根据合并后模型的校准集边际效用（每 GPU 秒）分配新增更新；最终质量必须在独立评估上报告，并完整计入训练、校准、合并系数搜索和采样开销。

## 核心可证伪主张

1. 固定总 GPU 秒数下，基于合并生成效用的分支预算分配，比等量更新改善最终生成质量。
2. 计入探测和系数搜索成本后，merged-quality utility 是比分支 local diffusion loss 更好的分配信号。
3. 若分支相互作用会改变边际排序，则通过最小 pairwise finite-difference 预测并检验其对 greedy 分配的影响。

## Closest Prior Work

| 工作 | 重叠点 | 可验证的差异 |
|---|---|---|
| [DeMe, CVPR 2025](https://arxiv.org/html/2410.06664v2) | 完全提供四个时间分支、consistency loss、TaskVector merge 与 FID 系数搜索；直接 Baseline | 不改变方法组成；拟检验的是新增更新如何在固定总 GPU 秒数内跨分支分配 |
| [From Memorization to Parameter Interference](https://arxiv.org/html/2506.14126v2) | 研究 expert 训练时长和 early stopping 是否影响 merge | 语言设置依 individual expert validation plateau 停止；没有呈现固定 GPU 时间预算下按 merged-model marginal utility 动态分配更新 |
| [Trajectory Soup](https://arxiv.org/html/2609.37169v1) | 固定预算中训练多条轨迹并合并 | 使用等 branch horizon 与 validation checkpoint selection；拟议差异是不同 DeMe specialists 的自适应不等时长和合并边际信号 |
| [Are we Merging the Right Models?](https://arxiv.org/abs/2607.11997) | 研究 expert duration 和 merge quality 的耦合 | 主要是 LLM expert duration 对 merge 结果的系统评估，不是逐分支固定预算调度 |
| [SMAT](https://arxiv.org/abs/2609.33437) | merge-aware training | 训练时采样模拟 Scale/Mask/Perturb merge states；不是以实测 merged utility 选定下一分支更新时间 |
| [Adaptive Non-Uniform Timestep Sampling](https://openaccess.thecvf.com/content/CVPR2025/html/Kim_Adaptive_Non-Uniform_Timestep_Sampling_for_Accelerating_Diffusion_Model_Training_CVPR_2025_paper.html) | 扩散训练中按 timestep 分配优化关注 | 为共享 denoiser 调整 timestep sampling；拟议方法在已固定独立 expert 上分配训练更新并以最终参数合并质量为目标 |

另有相邻方向 Diff-MoE 使用 timestep 专家/动态路由，但采用多专家架构，不等同于固定 DeMe specialists 的训练时长调度。

## 新颖性判断

- **初审分数**：5/10（MEDIUM；作为有明确近邻但仍有可验证增量的早期假设）
- **建议**：PROCEED WITH CAUTION
- **当前结论**：文献新颖性仍是 MEDIUM；短程运行已提供机制可行性证据，但没有质量增益或预算优势证据。
- **一句话 delta**：在 DeMe 固定四分支和 merge formula 下，测试是否能在完整计入所有校准/搜索成本后，按合并模型边际效用分配固定 GPU 秒数，优于等量或 local-loss 引导的预算。
- **使 delta 足够扎实的证据**：
  1. equal、static unequal、local-loss 与 merged-utility 都用完全相同的总 GPU 秒数与 merge coefficient calibration protocol。
  2. 比较同时报告固定系数与相同再校准流程，排除“只是 task vector rescaling/额外调权”的解释。
  3. 训练时长、calibration、被丢弃探测、系数搜索、merge 和 final sampling 全部算入预算。
  4. 最终生成质量与 calibration 使用不重叠数据；增加训练种子并报告不确定性。
  5. 小型 pairwise interaction 检查显示 greedy marginal ranking 能预测或能被证伪，而不是仅报告相关性。

**主要薄弱处**：expert 训练时长、固定预算多分支训练、merge-aware objective 已经分别出现；MA-BA 的增量容易变成对校准/搜索不计费的 heuristic。若优势只对比 equal allocation，或随额外校准预算消失，主张会很薄。

## 初步机制结果后的证据状态

本轮真实运行已补上可行性证据：四个 timestep branch 各完成五次更新，TaskVector 范数为 0.3188、0.2930、0.2521、0.2156；固定 DeMe 合并公式最大参数误差 2.38e-7，16 张 50-step DDIM 样本成功生成。该结果说明现有实现链路可运行。

这些五步范数与 loss 不构成分支效用排序或质量结果；没有 FID/KID、独立评估或预算对照。MA-BA 新颖性判断仍为 MEDIUM / PROCEED WITH CAUTION，当前实证状态从“无运行证据”更新为“只有机制可行性，无研究增益证据”。后续只保留两项可证伪主张：固定完整预算下 merged-utility allocation 是否优于 equal/local-loss；calibration marginal utility 是否比 local loss 更能预测独立评估的边际 FID 变化。控制组与评估隔离见实验计划。

## 资料覆盖限制

本地 paper-library 检查没有找到 papers/、literature/ 或 AGENTS.md 指定的论文 PDF，因此本地文献没有贡献。外部检查以 arXiv/CVPR primary sources 为主，属于相关工作的初步筛查，不宣称 exhaustive survey。搜索覆盖 DeMe、expert duration/early stopping、fixed-budget trajectory branching、merge-aware training 和 diffusion timestep sampling；发布中的工作可能继续变化。

