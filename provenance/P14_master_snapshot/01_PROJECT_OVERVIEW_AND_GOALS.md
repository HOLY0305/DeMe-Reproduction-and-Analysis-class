# 项目概况与研究目标

## 研究对象

DeMe（Decouple-Then-Merge）把扩散模型的去噪训练视为多个 timestep 任务：从一个预训练模型出发，训练多个时间段专家，以一致性损失和概率 timestep 抽样保留跨区间知识，并用参数空间 Task Vector 合并成单一模型。论文动机是减少跨 timestep 任务干扰，同时保留单模型推理开销。论文正文指出每个 timestep 区间单独微调，使用 Consistency Loss、Probabilistic Sampling 和 identity-initialized Channel-wise Projection，最终按 task vectors 合并。[论文方法](https://arxiv.org/html/2410.06664v2)

本项目最初目标是复现 CIFAR-10 DeMe。工作随后从工程与方法复现延伸到三类有证据的研究问题：预训练基座是否改变 DeMe 收益、采样协议是否改变对照排序、专家参数偏移/合并强度是否影响最终图像分布。最后实施了一个预算近似匹配的共享模型对照（Pooled）和一个固定 L2-SP 训练组合（P13）。实验阶段至 P13 已结束。

## 研究问题的演变

1. **训练链路是否真实可运行？** P05–P06 从源码契约审计、环境建立转到训练、checkpoint、EMA、合并及 FID 的真实运行。
2. **DeMe 是否改善本地 CIFAR 模型？** 先完成 Adapter-only，再修正为全 U-Net Full DeMe。两者训练范围不同，需分别标记。
3. **分支训练预算/merge utility 是否可作 MA-BA 信号？** 用静态 horizon、在线四臂和 held-out local loss 检查；在线结果没有证明有效 utility 分配，且信号成本高，方向暂停。
4. **FID 差距是否是代码问题？** 对 fixed noise、权重、scheduler 和 reference statistics 做已有数值核对。原始本地 Raw DDPM 13.363528 对论文 Table 1 的 4.42 仍没有单一已证实根因。
5. **强 EMA 基座上 DeMe 的额外收益是否不同？** 对 Google non-EMA 和 VainF EMA 固定权重分别做 Full DeMe；但两基座不是严格配对的 EMA/non-EMA 同时点模型，不能解释成 EMA averaging 的因果效果。
6. **EMA 上 Equal 较弱是否因为合并太强或采样代码不一致？** P11 对预设 global scale 和 P100 `prev_timestep` 做控制诊断。
7. **专家拆分是否超过共享训练？锚定是否有效？** P12 训练单个 Pooled 80K；P13 在 DeMe 训练目标中加入固定 λ=1e-6 L2-SP。后者缩小参数偏移但未提升相同 merge scale 的 FID。

## 最终取得的能力与结果

- 在 CIFAR-10 上完成四支、每支 20K 的真实 Full DeMe 训练；对 Google non-EMA 和 VainF EMA 两个固定基座各有四专家权重。
- 建立完整的身份追踪：基座和数据 manifest、checkpoint SHA、训练状态、merge 权重、采样 timestep、FID reference 与生成 noise bank。
- 训练后 merge scale 确实影响固定 EMA 专家集合的 FID；EMA P50 下 scale=0.5 得到 5.408983，低于 Equal 6.673130。它是固定训练轨迹的后处理选择结果，不是新训练算法。
- P100 legacy 的 9 个 `prev_timestep` 与 endpoint 序列下一项错位，corrected 实现让 100 次更新与时间表相邻项一致；EMA Raw/Equal 的 corrected 50K 排序与 legacy 不同。
- 当前一条 Pooled EMA 80K 训练轨迹在 P50/P100 corrected 均低于 Raw/DeMe Equal；预算虽匹配，优化器状态与 scheduler 轨迹不相同。
- L2-SP λ=1e-6 确实进入训练并大幅缩小 Task Vector，但 Equal 和 scale 0.5 都未胜过同 scale 原 DeMe；这是一项已完成的负结果。

## 不属于项目结论的主张

- 不能宣称严格数值复现 DeMe 论文 FID 3.51。
- 不能将 4.42 直接视作本地 Google non-EMA、P50 固定协议应复现的数值。
- 不能说 EMA averaging 导致收益变化，或“更强基座必然降低 DeMe 收益”。
- 不能把一个 Pooled seed推广到所有共享训练，也不能把一个 λ 的 L2-SP 负结果推广到所有 L2-SP 配置。
- 不能把 FID 经筛选后的 global scale 选择包装为原创训练算法。

建议课程项目表述：**DeMe 扩散模型微调的复现、基座与采样协议敏感性研究，以及训练型正则化适配实验的实证评估。** 这只是项目归档定位，不是已完成的课程论文题目或新算法声明。
