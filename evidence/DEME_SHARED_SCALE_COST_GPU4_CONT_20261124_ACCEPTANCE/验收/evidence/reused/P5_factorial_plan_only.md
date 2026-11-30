# DeMe / MA-BA 候选方向比较

日期：2026-10-28

## 文献与判断范围

按 ARIS 的 research-lit、novelty-check、experiment-plan 流程整理。ARIS 论文元数据核验为 10/10 PASS；本地论文 PDF 库为空，故以下是基于可核验的一手论文页面与摘要所做的聚焦比较，不是穷尽式系统综述。新近 2026 工作仍属预印本，下面只把它们视作明确的近邻问题，不把其结论当作扩散模型上的验证。

DeMe 已将不同 timestep 段拆成独立微调模型，再合并参数任务向量；论文也分析了分支任务向量的幅度差异。因此“不同 timestep 的分支不同”或“task vector 不同”本身不能作为新颖性主张。[DeMe, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Ma_Decouple-Then-Merge_Finetune_Diffusion_Models_as_Multi-Task_Learning_CVPR_2025_paper.html)

## A. 低成本 Merge-aware 训练资源分配

**科学问题。** 在固定总训练计算下，基于合并模型短期边际收益的分支效用，能否预测后续延长训练的合并质量收益？该效用能否以低于它所节省的训练计算的成本测得？

**方法差异。** DeMe 训练分开的 timestep 分支并在训练后做参数合并；候选 A 再根据合并模型质量改变各分支训练时长。Adaptive Non-Uniform Timestep Sampling（ANTS）调整的是单个共享模型的 timestep 抽样概率，并以梯度更新对目标的影响为依据。候选 A 的决策对象是独立分支的更新预算，观测量是合并后的生成质量；二者处于相邻问题，但算法路径不同。[ANTS, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Kim_Adaptive_Non-Uniform_Timestep_Sampling_for_Accelerating_Diffusion_Model_Training_CVPR_2025_paper.html)

**现有证据。** seed 20261031 的两组 2,048 样本 utility bank 都得到 B1>B0>B2>B3，表明该训练轨迹内的短窗口排序对这两组噪声输入稳定。最终 Merge-aware 的 50K FID 为 10.7994，Equal 为 10.7312；Merge-aware 少了 24.4K 分支更新，故最终差异不能单独归到分配规则。新完成的 10K 同样本数对照将结果拆为：Equal-14K 相对 Equal-20.1K 恶化 +0.1816 FID；在同为 56K updates 下，Merge-aware 分配相对 Equal-14K 的点估计改善 0.0615 FID，但区间跨零。它显示更新量减少可解释主要的点差，当前分配没有显示劣势。utility 共测 9 个候选、每候选两组样本；约 96.6% 的候选评估墙钟时间花在采样。held-out local-loss 探针排序不稳定。

**关键未知。** 校准区间 8K→12K 的效用排序能否预测 12K 以后的分支边际收益；低成本信号能否跨训练轨迹保持排序；测量费计入后能否胜过 Equal。

**关键下一验证。** 利用已有 12K 与 14K checkpoint，检验 8K→12K 的utility排序能否预测真实 12K→14K 各分支收益；同时对已获分配的 B0/B1 做联合 merge 交互对照。完整输入、6 个合并组合与判定标准见 [NEXT_EXPERIMENT_PLAN.md](NEXT_EXPERIMENT_PLAN.md)。这一步只生成小规模 FID bank，不训练。

**继续标准。** 不以两组噪声 bank 的稳定排序作为成功标准。至少需要跨训练轨迹的 held-out 排序一致、实际合并质量增益超过配对 FID 的采样不确定性，且计入测量耗时后仍优于 Equal。否则停止当前 FID-probe 分配规则；保留“分支预算是否可优化”这一问题。

## B. 分支冲突、任务向量交互与合并兼容性

**科学问题。** DeMe 的 timestep 专家之间是否存在可测的参数或功能交互，导致单分支短期收益不能加总成最终合并收益？这些交互能否预测哪些分支组合改善或损害生成质量？

**方法差异。** DeMe 使用加权 task-vector 合并；TIES-Merging 研究一般微调任务之间的冗余参数和符号冲突，采用修剪与符号共识处理冲突。[TIES-Merging](https://arxiv.org/abs/2306.01708) 近期 task-vector 研究将功能非加性交互作为显式对象，但主要在语言模型任务合并中研究，并报告交互依赖输入和模型设置。[When Do Task Vectors Interfere?](https://arxiv.org/abs/2608.09490) 另一个近期预印本报告，输出侧交互量可能无法预测模型合并崩塌。[Reading the Gate, Not the Interference](https://arxiv.org/abs/2608.11797) 因此候选 B 不能停在参数 cosine、范数或单一输出差值；可检验的增量应聚焦同一扩散 U-Net 在不同噪声 timestep 上的分支交互，并验证其对合并 FID 的预测力。

**现有证据。** 在线 utility 的分支排序与未播种 formal-baseline utility 排序相反，且 local-loss 排序在探针之间不稳定。当前记录没有测量 pairwise task-vector 交互或合并 U-Net 的功能交互；因此它们目前是解释负结果的候选机制，不是已证实原因。分支 checkpoint、合并代码、9 个小样本 utility 结果均已保存，可复用。

**关键未知。** timestep 条件的交互是否超出独立主效应；参数几何是否能预测功能交互；功能交互是否能预测生成 FID，而非只预测 held-out denoising loss。

**最小验证。** 复用 8K/10K/12K checkpoint，选 B0 与 B1 做 2×2 factorial merge：两支均在基线、仅 B0 延长、仅 B1 延长、两支都延长。固定真实 CIFAR 图像与高斯噪声，按四个 timestep 区间计算 epsilon 输出的交互项；同时计算任务向量符号冲突与夹角。将交互预测与已存单分支 utility 对照，若代理信号有区分力，再对联合组合做一次小样本生成 FID。

**继续标准。** 功能交互须能在未用于构造该分数的分支组合上，预测合并指标方向，并比 local-loss 或单纯向量范数提供额外信息。若只有参数 cosine 相关，或功能交互不能预测生成质量，就不把它发展成新合并算法。

## C. Adapter-only DeMe 的分支容量分配

**科学问题。** 固定可训练参数总量时，给不同 timestep 分支分配不同 adapter 容量，是否能提高合并质量或降低达到同等质量所需的参数数？

**方法差异。** AdaLoRA 将低秩参数预算分配到不同权重矩阵；TimeStep Master（TSM）为不同 timestep 训练 LoRA 专家，再用核心与上下文专家混合进行推理。[AdaLoRA](https://arxiv.org/abs/2303.10512) [TSM](https://arxiv.org/abs/2503.07416) 候选 C 需要将问题收窄为 DeMe 分支训练时的总 adapter 参数预算如何按 timestep 分配，再依 DeMe 的固定加权合并评测；不能将“分支容量不均”单独视作新颖。

**实现核查与现有证据。** 当前固定补丁虽然通过 --add_lora_layer 开关启用，实际创建的是 9 个 identity-initialized、full-rank 1×1 Conv2d adapter，而非标准 LoRA。每个分支可训练参数为 491,520；已有实验各分支容量固定，未做容量分配对照。故当前 checkpoint 只能支持权重谱与更新幅度的描述分析，不能证明非均匀容量有益。

**关键未知。** 在同一训练与合并设置下，容量预算和 timestep 专业化是否有交互；候选容量分配是否优于 uniform 参数预算；结果是否与已有 timestep LoRA 专家方案产生实质区别。

**最小验证。** 先从现有 adapter checkpoint 计算每层有效秩、奇异值能量和 branch task-vector 能量，作为描述性分析，不作因果结论。若该分析显示容量瓶颈，再做固定总参数预算的 uniform 与单一预注册非均匀分配对照，保持初始化、数据顺序、optimizer updates、merge 权重一致；和 TSM 的 timestep-expert 设定作明确基线比较。

**继续标准。** 至少在独立训练种子下，非均匀参数预算需改善配对生成质量且超过采样不确定性，或以更少总参数达到与 uniform 相当的质量。只观察到 adapter 谱不均衡，不足以进入新算法开发。

## 当前路线判断

A 是当前最清晰、最直接可证伪的方向：等更新量分解给出有利但不确定的点估计，所以下一步应检验效用能否跨 checkpoint 区间预测各支真实收益。先验证这一点，再决定是否保留当前 MA-BA 分配规则。B 的交互量作为同一 checkpoint factorial 的机制观测；若交互不能解释生成质量，就停止该机制分支。C 当前没有容量干预证据，且近邻工作较直接，暂缓训练。
