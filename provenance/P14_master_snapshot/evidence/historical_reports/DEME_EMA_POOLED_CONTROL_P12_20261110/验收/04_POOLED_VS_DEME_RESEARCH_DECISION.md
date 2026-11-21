# Pooled vs DeMe：科研判断

## 结论

在本轮固定的 VainF EMA checkpoint、DeMe-objective、训练数据和采样协议下，**一个共享 Student 连续训练 80K updates 没有改善 Raw，且两种采样协议下都明显逊于 DeMe Equal**：

- P50：Pooled `8.031946`，Raw `7.092783`，DeMe Equal `6.673130`。
- P100 corrected：Pooled `6.798355`，Raw `5.610439`，DeMe Equal `5.444441`。

DeMe Equal 相对 Raw 的改善分别为 `0.419653` 和 `0.165998` FID。Pooled 相对 Raw 则分别变差 `0.939163`（13.24%）和 `1.187916`（21.17%）。协议内相同初始噪声 hash 已逐 batch 核对一致，因此这些差异不是噪声 bank 不同造成的。5 万样本 FID 是固定模型上的生成样本估计，不代表训练随机种子方差。

## 对研究问题的回答

1. **共享继续微调有没有收益？** 没有。两种正式协议下 Pooled FID 都高于未训练的 EMA Raw。
2. **四专家 DeMe 是否有额外优势？** 在这次固定对照中有。DeMe Equal 在 P50 和 corrected P100 均优于 Pooled，方向一致，差约 `1.36` FID。
3. **DeMe 是否仅靠合并尺度选择获益？** Equal 本身已优于 Raw 与 Pooled。P50 的 scale 0.5 进一步达到 `5.408983`，但这只说明所选缩放模型的性能更好，不能归因成纯专家化作用。
4. **P100 是否改变结论？** 没有。使用数学一致的 corrected P100 后，Raw、Equal、Pooled 的排序仍是 Equal 优于 Raw、Raw 优于 Pooled。
5. **四专家结构是否普遍有效？** 不能据此推广。结果限于一个 EMA 基座、一个 pooled seed、一套训练配置和两个固定采样协议。

## 解释边界

这是同一 DeMe 训练目标下的预算匹配控制：两边均含噪声预测 MSE 和冻结 Teacher consistency loss，名义总量均为 80K optimizer updates、effective batch 64。主要结构差异是 DeMe 四个独立 timestep Student 与 Task Vector Equal 合并，Pooled 则为一个覆盖全 timestep 的 Student，不合并。

这不是只改变“有没有专家”的完美因果对照：Pooled 采用一条连续 80K cosine scheduler 和一套 AdamW moments；DeMe 使用四条各 20K cosine scheduler 和四套 moments。DataLoader 的 3,125 个 microbatch 与 accumulation=4 不整除，Pooled 日志表明有 102 个 epoch 尾部 update 只累积一个 microbatch；名义有效 batch64不是每个 update 都实际达到。按相同训练器结构，DeMe 四支预计共约100个此类尾部更新，累计样本暴露与 Pooled 仅差约96张，整体预算仍高度接近，但优化轨迹不同。

此外，Pooled 不是单纯的原始 DDPM MSE fine-tuning；它保留 DeMe consistency objective 和 pooled timestep 采样。当前结果比较的是“共享 DeMe-objective 训练”与“四专家 DeMe + 合并”两种方案。

## 科研决策

本实验支持在当前设置下保留 DeMe 四专家方案作为更强的 EMA 对照；不支持把普通共享微调作为等效替代。它是重要的 Baseline 控制结果，**不是新的方法贡献**。单次 Pooled seed 不能排除训练随机性，也不能证明所有 EMA 或高质量基座都需要专家分解。

若后续要提出训练型改进，值得检验的问题应是：**能否在训练过程中利用可验证的跨 timestep 质量/兼容性信号分配有限更新预算，使结果达到 DeMe Equal 的质量，同时减少四支完整微调的成本？** 这需要和 Equal Allocation、Pooled baseline 公平比较，且必须预先定义信号并用独立 seed 验证；单纯再调合并系数不构成算法改进。当前报告不启动该后续训练。

课程作业已具备两基座 DeMe 结果、合并强度诊断、采样协议校正和预算匹配 Pooled 控制，可支持严谨的复现与分析；若要声称新方法有效，还缺少可证伪的新算法、独立训练 seeds、必要消融及置信区间。本轮不作普适性或投稿级有效性结论。
