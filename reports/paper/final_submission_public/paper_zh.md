# 从尺度校准到相对权重优化：扩散模型时间步专家合并的实证研究

## 摘要

扩散模型的时间步专家可以在训练后合并为单一模型，但生成质量同时受专家构成、整体更新幅度和专家相对权重影响，而每个合并候选都需要通过多步采样进行评价。本文在 CIFAR-10 上分离专家构成与合并尺度，刻画固定专家集合的尺度响应，并分析专家更新聚合后的方向结构及嵌套搜索的阶段性收益。四专家的第一 Gram 主方向占总更新能量的 50.38%；等权系数方向与该 Gram 特征向量的平方对齐度为 98.37%，平均任务向量自身的平方范数则有 99.29% 位于对应参数空间主方向。在固定专家相对权重的实验中，五点尺度响应呈非单调变化；由 P50 选定的尺度应用于 corrected P100 后，FID 相对 Equal 分别降低 18.94% 和 17.56%。在所测嵌套候选路径上，五点尺度校准获得受限 17 点搜索相对 Equal 改善量的 90.11%；增加 12 个相对权重候选后，确认 FID 进一步降低 0.1388。五点搜索的逻辑探索评价量比 17 点集合少 70.59%。这些结果量化了时间步专家合并中的尺度敏感性、聚合能量变化及特定候选路径上的性能—评价成本权衡。

**关键词：** 扩散模型；时间步专家；模型合并；任务向量；尺度校准；相对权重

## 1 引言与相关工作

### 1.1 研究动机

扩散模型通过在不同噪声水平下学习去噪任务建立数据分布。不同时间步对应不同信噪比和去噪状态，共享模型需要在同一参数空间内协调这些学习目标。DeMe 将时间步划分为连续区间，分别训练时间步专家，并将专家相对于共同基座的参数更新合并为单一模型 [1]。这一设计将多任务训练与单模型推理连接起来，也将性能优化划分为两个相互关联的环节：专家如何学习，以及学习得到的更新如何被聚合。

训练资源分配、参数锚定、时间步损失重加权和合并后蒸馏都可改变专家学习或学生模型，但局部训练指标并不等同于合并模型的完整生成质量。本文的 L2-SP 对照中，各专家任务向量范数缩小，而同系数合并的 FID 高于基准 DeMe；这一结果促使我们单独考察训练完成后合并参数仍可利用的优化空间。

合并权重既决定哪些专家参与，也决定各专家的相对贡献及合成更新的整体幅度。DeMe 原文通过静态多维网格搜索选择合并权重 [1, §3.3; Supplementary §2]；由于每组权重都要经过多步反向采样和生成质量评价，搜索候选数直接关系到评价投入。若只比较删除专家前后的 FID，专家构成和合并系数总量同时变化，便无法分辨性能差异来自何处。

本文将非负权重表示为全局合并尺度与归一化的专家相对权重。固定专家集合和相对权重后，改变全局尺度沿同一参数方向移动合并位置；固定尺度后改变相对权重，则重新分配各专家的贡献。这个分解为受控比较提供了清晰坐标，也使尺度路径上的低维校准可以与相对权重扩展分开评价。

不同时间步专家承担不同局部去噪任务，但它们从共同基座出发并共享生成建模目标，因此累计参数更新可能含有共同方向成分。全参数 Gram 分解可以刻画专家集合中的方向能量，以及等权平均后哪些方向保留、哪些方向的净贡献减弱。若生成质量对沿平均方向的位置敏感，先校准该方向上的低维路径可能减少初始候选评价量；其价值及继续调整相对权重的边际收益需要通过生成实验判断。

基于此，本文先用受控实验分离专家构成与系数总量，再测量固定方向上的尺度响应及其跨条件表现，继而分析专家更新的聚合几何，最后比较嵌套候选路径上的确认性能与逻辑评价成本。

### 1.2 研究问题与贡献

本文关注三个递进的研究问题。第一，专家构成与合并尺度如何共同影响生成质量，固定专家后降低尺度的收益能否在已有不同配置中得到观察？第二，专家更新经过等权聚合后呈现怎样的参数空间方向结构？第三，在嵌套候选集合中，尺度校准及后续相对权重调整分别带来多少性能收益，需要多少评价量？

围绕这些问题，本文的主要贡献如下：

1. **识别专家合并中的尺度混杂与训练后优化空间。** 通过专家构成与合并系数总量的受控比较，分离早期专家删除实验中的两个因素，建立固定专家集合的尺度响应曲线，并汇总跨基座、采样协议及训练目标的尺度对照结果。
2. **刻画时间步专家更新的聚合几何。** 利用全参数 Gram 分解量化专家更新的能量分布、方向一致性及平均合并向量的方向集中程度，结合逐层矩阵谱分析区分两种不同层次的参数结构。
3. **量化分层合并的阶段性收益与评价成本。** 在统一探索—确认协议下分析五点尺度校准与受限 17 点扩展搜索，分解尺度与相对权重调整的观测收益，并结合候选评价量讨论评价预算受限时的合并参数选择。

### 1.3 相关工作

**扩散模型的时间步优化与专家合并。** DDPM 建立逐步加噪与反向去噪的生成框架，DDIM 提供可选择稀疏时间步的采样路径 [2; 3]。后续工作研究扩散模型的训练和采样设计，以及时间步损失权重 [4; 5; 6]。DeMe 将时间步区间作为相关任务，通过专家训练和参数合并缓解共享优化冲突 [1]。其原文第 3.3 节采用静态多维网格搜索选择专家权重，补充材料第 2 节说明以 FID 评价候选、采用 5K 图像筛选并报告 50K 结果 [1, §3.3; Supplementary §2]。这构成本文考察合并参数选择及其评价投入的直接背景。

**任务向量与参数合并。** Task Arithmetic 将微调模型相对于共享基座的差异表示为任务向量，并通过向量运算调节模型行为 [7]。Model Soups 研究微调权重平均，TIES-Merging 处理参数冗余与符号冲突，Diffusion Soup 将模型合并用于文本到图像扩散模型 [8; 9; 10]。这些方法展示了线性组合及冲突处理在不同合并场景中的作用。本文据此把权重和拆解为专家相对权重与全局尺度，并通过构成—尺度受控对照，检验时间步专家删除比较中两个因素是否混杂。

**更新几何、幅度校准与合并搜索。** Task Singular Vectors 在层级任务矩阵上研究奇异向量及其跨任务关系 [11]；When Shared Knowledge Hurts 分析共享谱方向累积并提出奇异值校准 [12]。MAGIC 对合并模型的特征或权重幅度进行校准 [13]，OptIMerge 则面向图像到图像扩散模型优化结构化合并参数 [14]。这些工作分别提供方向、幅度和可优化合并参数的研究背景。本文关注固定时间步专家集合中的全参数聚合能量、固定合并方向的尺度响应，以及在该尺度路径上继续扩展相对权重的阶段收益与评价量。训练阶段的参数锚定和时间步重加权分别参照 L2-SP 与 Min-SNR 的既有定义 [15; 6]。

![DeMe 框架与本文研究主线。](figures/architecture/figure1_va196_selected_A/fig.svg)

**图 1｜DeMe 框架与本文研究问题。** 时间步专家独立训练后，各自相对于共同基座的任务向量被合并为单一模型。本文考察合并尺度、专家更新几何，以及一维校准与受限多维权重搜索的性能和评价成本。

## 2 问题建模与实验设置

### 2.1 扩散过程与 DeMe 训练

实验使用 CIFAR-10 训练集的 50,000 张 RGB 32×32 图像，像素线性映射到 \([-1,1]\)。令训练时间步 \(t\in\{0,\ldots,999\}\)，噪声日程为线性 \(\beta_t\in[10^{-4},0.02]\)，前向加噪为

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\qquad
\bar\alpha_t=\prod_{j=0}^{t}(1-\beta_j),\qquad
\epsilon\sim\mathcal N(0,I).
$$

网络预测噪声 \(\epsilon\)。DeMe 将 1,000 个训练时间步划分为四个连续区间：B0 为 \([0,250)\)，B1 为 \([250,500)\)，B2 为 \([500,750)\)，B3 为 \([750,1000)\)。每个专家从同一基座初始化，以噪声预测损失和冻结教师一致性损失训练：

$$
L_{\mathrm{DeMe}}
=\mathbb E\|\epsilon_\theta(x_t,t)-\epsilon\|_2^2
+\mathbb E\|\epsilon_\theta(x_t,t)-\epsilon_{\theta_0}(x_t,t)\|_2^2.
$$

两项损失在基准配置下权重均为 1。每个 microbatch 以 0.4 概率从全局时间步范围采样，以 0.6 概率从对应专家的局部区间采样；分支选择按 microbatch 进行。基准专家各完成 20,000 次 optimizer update，使用 FP32 AdamW，\((\beta_1,\beta_2)=(0.95,0.999)\)，weight decay \(10^{-6}\)，初始学习率 \(2\times10^{-4}\)，500 次 warmup 后余弦衰减；microbatch 为 16，梯度累积 4 次。每支专家维护训练 EMA，在每次有效 optimizer update 后更新；其 warmup 衰减配置为最大 decay 0.9999、inv_gamma 1、power 0.75。正式任务向量由最终 EMA 专家权重相对对应有效基座计算。

模型为 CIFAR-10 U-Net，并在 Down、Mid 和 Up 路径插入 9 个单位初始化、无偏置的 1×1 通道投影层。Full DeMe 同时更新主干和投影层，共 36,237,827 个可训练参数；Adapter-only 设置冻结主干，仅更新 491,520 个投影参数。本文的 Scale-Matched 2×2 属于 Full DeMe；早期 Adapter-only 系数迁移搜索属于不同参数范围，不与该受控实验合并解释。

基座分为 Google non-EMA 与 VainF EMA 两类公开检查点。Google 权重来自 Hugging Face 模型 google/ddpm-cifar10-32 的固定 revision 267b167dc01f0e4e61923ea244e8b988f84deb80；VainF EMA 权重来自 Diff-Pruning v0.0.1 发布包 ddpm_ema_cifar10.zip，其转换来源为 CIFAR EMA checkpoint cifar10-ema-model-790000.ckpt。两者的发布来源和权重状态不同，不能作为同一步训练状态下仅改变 EMA 的单变量对照。完整尺度、更新几何和搜索比较使用转换后的 VainF EMA 基座及同一基座初始化的四个 EMA 专家；Google non-EMA 基座用于 Full DeMe 系数控制实验。

### 2.2 任务向量与合并尺度

令 \(\theta_0\) 为有效合并基座参数，\(\theta_i\) 为第 \(i\) 个专家参数。任务向量定义为

$$
\tau_i=\theta_i-\theta_0.
$$

线性合并写为

$$
\theta_{\mathrm{merge}}=\theta_0+\sum_{i=0}^{3}w_i\tau_i.
$$

对于非负合并权重，定义全局合并尺度

$$
s=\sum_{i=0}^{3}w_i.
$$

当 \(s>0\) 时，定义专家相对权重

$$
\alpha_i=\frac{w_i}{s},\qquad \sum_{i=0}^{3}\alpha_i=1,
$$

因此

$$
\theta(s,\boldsymbol{\alpha})
=\theta_0+s\sum_{i=0}^{3}\alpha_i\tau_i.
$$

当 \(s=0\) 时，合并模型为 Raw 基座，\(\boldsymbol{\alpha}\) 不具有唯一性。固定相对权重后，参数位移满足

$$
\|\theta(s,\boldsymbol{\alpha})-\theta_0\|_2
=s\left\|\sum_{i=0}^{3}\alpha_i\tau_i\right\|_2.
$$

因此，固定 \(\boldsymbol{\alpha}\) 时，全局尺度线性控制实际参数位移范数；改变相对权重时，系数总量本身不能确定实际位移范数。Scale-Matched 对照匹配的是合并系数总和，而非实际 L2 位移。四专家等权对应 \(\boldsymbol{\alpha}=\frac14\boldsymbol{1}\)，每位专家的实际系数为 \(s/4\)；其中 \(s=1\) 为 Equal。

有效基座与可合并状态依照 DeMe 实现确定：专家 Student 在初始化基座上添加投影模块，任务向量由同一有效基座计算；合并仅对符合条件的浮点状态条目累加任务向量，整数型与字节型状态保留基座值。本实验中 337 个可合并状态张量均为 float32，键、形状和数据类型相匹配。

### 2.3 基座、采样协议与 FID

FID 使用固定 CIFAR-10 train 50K 参考统计，生成侧为 50,000 张 RGB 32×32 图像，调用 pytorch-fid 0.3.0 的 InceptionV3 pool3 2048 维特征。低 FID 表示在该参考统计和实现下生成特征分布更接近参考分布 [16; 17]。正式主比较使用 50,000 张样本。P50 指 leading 50-step DDIM；P100 指 100-step DDIM。

P50 leading DDIM 的实际 50 个时间步为 980、960、……、20、0，\(\eta=0\)，使用 epsilon prediction、linear beta 及固定配置中的 clip_sample。P100 corrected 使用 endpoint 100-step 时间表，非终止步将前一时间步设为列表中的下一项，终止步 \(t=0\) 使用 final_alpha_cumprod；100 个转移均符合该相邻步规则。本地旧版 P100 与此时间表存在 9 处前序时间步错位。legacy 与 corrected 的 FID 分开呈现，因为索引修正改变了反向更新；该实现修正针对本地采样流程，不涉及 DeMe 原论文的方法。表 1 汇总关键锚点，逐项索引记录见附录 A。

| 基座与协议 | Raw FID-50K | DeMe Equal FID-50K | 说明 |
|---|---:|---:|---|
| Google non-EMA，P50 | 13.363528 | 9.640909 | Full DeMe 系数实验 |
| VainF EMA，P50 | 7.092783 | 6.673130 | 五点尺度和搜索比较基座 |
| VainF EMA，P100 legacy | 4.393660 | 4.731531 | 旧采样索引 |
| VainF EMA，P100 corrected | 5.610439 | 5.444441 | 修正后的 100 步索引 |

**表 1｜基座及采样协议锚点。** FID 均基于各行对应协议的 50K 生成样本。Google non-EMA 与 VainF EMA 是不同公开基座。

### 2.4 评价口径与比较原则

本文基于既有实验记录组织尺度响应、任务向量几何和嵌套候选搜索三类证据。FID-4992 表示探索阶段 4,992 张生成样本所得的候选筛选指标，FID-50K 表示赢家确认或正式比较的 50,000 张生成样本指标。二者用于不同阶段，不作横向替代。

在同一比较中，优先固定基座、采样协议、FID 参考统计、图像数和噪声 bank。主要 P50/P100 确认比较按每批 seed = 20261024 + batch_index、batch size 16 构造共同初始噪声；搜索探索使用 seed 20261109 的 312 批共同噪声。保存的逐批噪声哈希用于核对实际配对关系。成对 bootstrap 的不确定性针对固定模型的生成样本索引，不代表训练随机种子方差。搜索评价成本采用候选数、逻辑探索图像量及包含赢家确认的完整逻辑评价量；实际新增评价量和运行时间另行记录。

## 3 时间步专家合并的尺度敏感性

本节从专家删除实验中的混杂因素出发，考察固定相对权重时合并尺度的作用，并将不同训练目标下的已有尺度对照纳入统一分析。评价指标均为各自配置下的 FID-50K。

### 3.1 专家构成与系数总量的解耦

早期 Google non-EMA Full DeMe 实验发现，将 B0 的合并权重由 0.25 降至 0，同时保留其他专家各 0.25 的权重，可使 FID 从 9.640909 降至 9.237117。该操作同时删除一个专家并将系数总和由 1 降至 0.75。为了区分这两个因素，我们比较保留四专家和删除 B0 两种构成，并在两种构成下分别设置系数总和 1.00 和 0.75。

| 专家构成 | 系数和 1.00 | 系数和 0.75 | 降低尺度后的 FID 改善 |
|---|---:|---:|---:|
| 保留四专家 | 9.640909 \([0.25,0.25,0.25,0.25]\) | 9.151351 \([0.1875,0.1875,0.1875,0.1875]\) | 0.489558 |
| 删除 B0 | 9.863944 \([0,\frac13,\frac13,\frac13]\) | 9.237117 \([0,0.25,0.25,0.25]\) | 0.626827 |

**表 2｜专家构成与系数总量的 2×2 受控比较。** Google non-EMA 基座，P50 leading DDIM。改善量为同一行较大尺度的 FID 减去较小尺度的 FID。

从表 2 横向比较可知，降低尺度在两种专家构成下均带来了 FID 改善。从纵向比较可知，匹配系数总和后，删除 B0 的 FID 分别高于四专家合并 0.223035 和 0.085766。因此，早期专家删除所获得的改善，可以通过保留全部专家并降低合并系数总量取得，而且在此处得到更低的 FID（9.151351）。

这一结果将研究问题从“是否应该删除某个专家”转向“如何在给定专家集合上选择合并位置”。由于相对权重改变也可能改变实际 L2 位移，表 2 分离的是专家构成与系数总量，而不是对两种构成进行实际参数位移范数匹配。

![保留四专家与删除 B0 条件下的系数总量控制。](figures/coordinate_redraw_v1/fig_02_scale_matched.svg)

**图 2｜专家构成与系数总量的 2×2 设计。** 四格对应表 2 的 Full DeMe 权重与 FID。

### 3.2 固定专家集合的尺度响应

为测量固定合并方向上的尺度响应，我们固定 VainF EMA 基座和四个 EMA 专家，只改变等比例合并尺度 \(s\)。五个候选为 \(\{0,0.25,0.5,0.75,1.0\}\)，对应的四专家权重向量依次为 \([0,0,0,0]\)、\([0.0625,0.0625,0.0625,0.0625]\)、\([0.125,0.125,0.125,0.125]\)、\([0.1875,0.1875,0.1875,0.1875]\) 和 \([0.25,0.25,0.25,0.25]\)。

| 全局尺度 \(s\) | 四专家系数 | FID-50K | 相对 Raw 变化 |
|---:|---|---:|---:|
| 0 | \([0,0,0,0]\) | 7.0927834750 | — |
| 0.25 | \([0.0625,0.0625,0.0625,0.0625]\) | 5.7756970823 | −1.317086 |
| 0.50 | \([0.125,0.125,0.125,0.125]\) | 5.4089827665 | −1.683801 |
| 0.75 | \([0.1875,0.1875,0.1875,0.1875]\) | 5.6759614239 | −1.416822 |
| 1.00 | \([0.25,0.25,0.25,0.25]\) | 6.6731304057 | −0.419653 |

**表 3｜固定四专家的五点全局尺度实验。** VainF EMA 基座，P50 leading DDIM，FID-50K。

四个非零尺度均获得低于 Raw 的 FID，而完整等权合并并非这条路径上的最佳观测位置。在所测五个尺度中，\(s=0.5\) 的 FID 最低；尺度与 FID 呈非单调关系。相较 Equal，FID 从 6.673130 降至 5.408983，绝对降低 1.264148，约为 18.94%。由此可见，沿同一合并方向增加更新幅度并不保证生成质量持续改善。既有专家的训练成果可以在不同合并位置呈现不同的生成性能，尺度本身因而构成一个可独立调整的变量。

![固定四专家在五个合并尺度下的 P50 FID。](figures/coordinate_redraw_v1/fig_03_scale_curve.svg)

**图 3｜全局合并尺度与生成质量。** 左侧曲线展示五个实测点，右侧示意沿固定参数方向改变合并尺度；折线仅连接有序观测点。

### 3.3 尺度选择在采样协议之间的迁移

尺度响应是否仅与某一采样步数有关？我们将 P50 五点实验中 FID 最低的尺度 \(s=0.5\) 直接应用于修正后的 100 步 DDIM，保持专家参数及相对权重不变。Corrected P100 中，Equal 的 FID 为 5.444441，尺度校准后的 FID 为 4.488657，下降 0.955784（17.56%）。与 P50 的 18.94% 改善相对应，这一结果表明由 P50 确定的尺度在另一采样步数下仍然具有收益。

该迁移实验改变的是采样协议，未在 P100 上重新选择尺度。两种协议共用同一专家集合，P100 的最低 FID 尺度并未由本实验确定。采样索引修正及同噪声样本见附录 A。

### 3.4 不同训练目标下的尺度校准收益

训练目标决定任务向量的形成过程，合并尺度决定这些更新在训练结束后的应用幅度。为考察尺度响应是否仅存在于基准 DeMe 的训练轨迹中，本文进一步整理 L2-SP 与 Min-SNR-5 的已有合并对照。

L2-SP 在专家训练目标中加入相对初始化基座的参数惩罚 [15]：
$$
L_{\mathrm{L2SP}}=L_{\mathrm{DeMe}}+\frac{\lambda}{2}
\sum_{j\in\mathcal S}(\theta_j-\theta_{0,j})^2,\qquad \lambda=10^{-6},
$$
其中 \(\mathcal S\) 为 Student 的可训练参数。该配置使四专家任务向量范数缩小约 71%–81%，但相同合并系数下没有取得更低 FID：P50 Equal 为 6.958768（原 DeMe 为 6.673130），P50 \(s=0.5\) 为 5.840133（原 DeMe 为 5.408983），corrected P100 Equal 为 5.714433（原 DeMe 为 5.444441）。在该配置中，训练阶段的参数锚定与训练后沿固定方向调整尺度产生了不同的结果。

Min-SNR-\(\gamma\) 按时间步信噪比加权噪声预测损失 [6]。本实验采用固定 \(\gamma=5\)：
$$
w(t)=\min\left(1,\frac{5}{\mathrm{SNR}(t)}\right),\qquad
\mathrm{SNR}(t)=\frac{\bar\alpha_t}{1-\bar\alpha_t}.
$$
教师一致性项保持原权重。在线性 beta schedule 下，\(t=0,\ldots,129\) 的 \(w(t)<1\)，\(t=130,\ldots,999\) 的权重为 1。P50 Equal 的 FID 为 6.881379，比原 DeMe Equal 高 0.208248；\(s=0.5\) 的 FID 为 5.496311，比原 DeMe 同尺度高 0.087328。

为将上述观察与第 3.1—3.3 节联系起来，表 4 汇总各条件下由 Equal 过渡至已评价较小尺度的 FID 变化。表内每一行仅比较自身的基座、专家训练配置和采样协议。

| 基座 / 专家训练配置 | 采样协议 | 较小尺度 | Equal FID | 校准 FID | FID 改善量 | 相对改善 | 验证类型 |
|---|---|---:|---:|---:|---:|---:|---|
| Google non-EMA / DeMe | P50 | 0.75 | 9.640909 | 9.151351 | 0.489558 | 5.08% | 不同基座下的局部尺度对照 |
| VainF EMA / DeMe | P50 | 0.50 | 6.673130 | 5.408983 | 1.264147 | 18.94% | 完整五点尺度响应 |
| VainF EMA / DeMe | Corrected P100 | 0.50 | 5.444441 | 4.488657 | 0.955784 | 17.56% | 将 P50 选定尺度迁移至另一采样协议 |
| VainF EMA / L2-SP | P50 | 0.50 | 6.958768 | 5.840133 | 1.118635 | 16.08% | 不同训练目标下的尺度配对 |
| VainF EMA / Min-SNR-5 | P50 | 0.50 | 6.881379 | 5.496311 | 1.385068 | 20.13% | 不同训练目标下的尺度配对 |

**表 4｜不同证据类型下的尺度对照。** 所有 FID 均为 FID-50K，相对改善为各行 FID 降低量除以该行 Equal FID。Google non-EMA 行来自表 2；其余行为相应基座、训练配置及采样协议下的既有评价。

表 4 汇集了验证职责不同的几类证据。五点尺度曲线直接显示固定 VainF EMA 专家在 P50 下的非单调响应；corrected P100 行将 P50 上选定的 \(s=0.5\) 原样迁移，检验该尺度在另一采样协议中的表现；Google non-EMA、L2-SP 和 Min-SNR-5 行则是各自条件下的局部尺度配对。它们不是独立训练重复，也不共同构成某个尺度的跨配置最优性检验。

L2-SP 专家各自的任务向量范数较基准缩小约 71%–81%，但相同系数下 FID 高于基准 DeMe；在 L2-SP 配置内部，从 Equal 降至 \(s=0.5\) 后 FID 又降低 1.118635。这里比较的是各专家向量范数与训练后合并位置的不同变化，不能由专家范数直接推得合成向量范数。该结果说明训练期间改变任务向量形成过程，与训练后沿给定合并方向选择位置属于不同的优化环节。

## 4 专家更新的聚合几何

第 3 节通过固定相对权重的实验确认了尺度的独立作用。本节进一步刻画这条等权合并路径在参数空间中的方向结构，关注 VainF EMA 四个 20K 专家各自的更新如何聚合为平均任务向量。

### 4.1 Gram 矩阵与参数空间主方向

将四个任务向量组成矩阵
$$
T=[\tau_0,\tau_1,\tau_2,\tau_3]\in\mathbb{R}^{D\times4},
\qquad G=T^\top T.
$$
对 \(G\) 作特征分解。令 \(q_k\) 为四维专家系数空间中的单位特征向量，
$$
Gq_k=\lambda_kq_k,\qquad \|q_k\|_2=1.
$$
当 \(\lambda_k>0\) 时，对应的高维参数空间单位方向为
$$
u_k=\frac{Tq_k}{\sqrt{\lambda_k}}.
$$
因此，\(q_k\) 描述专家系数空间中的组合，\(u_k\) 表示该组合在模型参数空间中的方向。平均任务向量为
$$
d=\frac14T\boldsymbol{1}.
$$
第一主方向占四个任务向量总更新能量的比例定义为
$$
\rho_1=\frac{\lambda_1}{\operatorname{tr}(G)}.
$$
本分析采用未中心化 Gram 矩阵；特征值比例表示四个任务向量的总更新能量分解，不是中心化 PCA 的方差解释率。

特征向量整体符号任意。以下将 \(q_1\) 的符号选为使四个专家在第一参数空间方向上的投影为正；投影同号表示四个更新在该方向上的方向一致性。对任一专家，
$$
\tau_i^\top u_1=\sqrt{\lambda_1}q_{1,i}.
$$
记第一方向的正交投影算子为 \(P_1=u_1u_1^\top\)，则平均任务向量在第一方向上的平方范数比例为
$$
\frac{\|P_1d\|_2^2}{\|d\|_2^2}
=\cos^2(d,u_1).
$$

### 4.2 专家集合的多方向结构与平均更新的集中性

四个任务向量的 Gram 特征值依次为 9369.6194、4161.1179、3343.3744 和 1724.4385；第一特征值占总更新能量的 50.3782%。第一系数空间特征向量取正向符号后为
$$
q_1=[0.40860036,0.46108401,0.55564878,0.55830253]^\top.
$$
四专家在参数空间第一主方向上的投影分别为 39.5512、44.6315、53.7850 和 54.0419。平均任务向量范数为 48.1740，与 \(u_1\) 的余弦相似度为 0.99643677，其自身平方范数的约 99.29% 位于第一主方向。

为解释专家集合的一半总能量如何对应于高度集中的平均更新，令单位等权系数方向
$$
e=\frac12\boldsymbol{1},\qquad \|e\|_2=1.
$$
于是 \(d=\frac12Te\)。利用 \(T\) 的 Gram 特征分解及 \(u_k=Tq_k/\sqrt{\lambda_k}\)，可将平均任务向量写为
$$
d=\frac12\sum_{k=1}^{4}\sqrt{\lambda_k}(q_k^\top e)u_k,
\qquad
\|d\|_2^2=\frac14\sum_{k=1}^{4}\lambda_k(q_k^\top e)^2.
$$
因此，平均向量落在第一参数空间主方向上的能量比例为
$$
\frac{\|P_1d\|_2^2}{\|d\|_2^2}
=
\frac{\lambda_1(q_1^\top e)^2}
{\sum_{k=1}^{4}\lambda_k(q_k^\top e)^2}.
$$
第一主方向在平均向量中的集中程度由两部分共同决定：第一特征值所代表的参数空间能量，以及等权系数方向与相应 Gram 特征向量的对齐程度。由已有 \(q_1\) 得 \(q_1^\top e=0.99181784\)，故 \((q_1^\top e)^2=98.3703\%\)。这是四维专家系数空间中的平方对齐度；它与平均向量自身能量中第一参数空间方向占 99.2886% 的比例使用不同分母。系数空间的高度对齐，加上其余系数方向在谱展开中的加权贡献较小，解释了等权平均更新的方向集中性。

进一步比较平均单专家能量与平均向量能量。定义
$$
E_{\mathrm{expert}}=\frac14\sum_{i=0}^{3}\|\tau_i\|_2^2
=\frac14\operatorname{tr}(G),\qquad
E_{\mathrm{mean}}=\|d\|_2^2.
$$
令 \(P_1=u_1u_1^\top\)，则第一方向及其正交补空间中的专家平均能量分别为
$$
E_{\mathrm{expert},\parallel}=\frac14\sum_i\|P_1\tau_i\|_2^2
=\frac{\lambda_1}{4},\qquad
E_{\mathrm{expert},\perp}=\frac{\operatorname{tr}(G)-\lambda_1}{4}.
$$
平均向量在两个子空间的能量为
$$
E_{\mathrm{mean},\parallel}=\|P_1d\|_2^2,\qquad
E_{\mathrm{mean},\perp}=\|(I-P_1)d\|_2^2.
$$
由谱展开可得
$$
E_{\mathrm{mean},\parallel}=\|P_1d\|_2^2
=\frac{\lambda_1}{4}(q_1^\top e)^2,
\qquad
E_{\mathrm{mean},\perp}=\frac14\sum_{k=2}^{4}\lambda_k(q_k^\top e)^2.
$$
定义各子空间的聚合能量保留比例
$$
R_{\parallel}=\frac{E_{\mathrm{mean},\parallel}}{E_{\mathrm{expert},\parallel}},
\qquad
R_{\perp}=\frac{E_{\mathrm{mean},\perp}}{E_{\mathrm{expert},\perp}}.
$$
代入 \(E_{\mathrm{expert},\parallel}=\lambda_1/4\) 可得
$$
R_{\parallel}=(q_1^\top e)^2.
$$

| 诊断量 | 数值 | 定义 |
|---|---:|---|
| Gram 第一特征值 | 9369.6194 | \(\lambda_1\) |
| 第一方向更新能量比例 | 50.3782% | \(\lambda_1/\operatorname{tr}(G)\) |
| 平均任务向量范数 | 48.1740 | \(\|d\|_2\) |
| 平均更新与第一方向余弦 | 0.99643677 | \(\cos(d,u_1)\) |
| 平均更新第一方向平方投影比例 | 约 99.29% | \(\|P_1d\|_2^2/\|d\|_2^2\) |
| 正交残差平方范数比例 | 约 0.71% | \(1-\|P_1d\|_2^2/\|d\|_2^2\) |
| 四专家在第一方向上的投影 | 39.5512, 44.6315, 53.7850, 54.0419 | \(\tau_i^\top u_1\) |

**表 5｜时间步专家的全参数更新几何。** 分析覆盖 337 个可合并 float32 张量，共 36,237,827 个元素；特征值比例按未中心化 Gram 总能量计算。

| 能量分量 | 专家平均平方范数能量 | 平均任务向量平方范数能量 | 聚合能量保留比例 |
|---|---:|---:|---:|
| 第一主方向 | 2342.4048 | 2304.2298 | 98.3703% |
| 正交补空间 | 2307.2327 | 16.5092 | 0.7155% |
| 总体 | 4649.6376 | 2320.7390 | 49.9123% |

**表 6｜专家集合与等权平均向量的子空间能量比较。** 专家平均能量为四个任务向量平方范数的算术平均；平均向量能量为 \(d\) 的平方范数。子空间保留比例以相应子空间的专家平均能量为分母。

表 6 显示，专家集合在第一主方向和正交补空间中各自包含相近的平均能量；等权聚合保留了第一方向能量的 98.37%，而正交补空间净能量约为专家平均正交能量的 0.72%。因此，99.29% 表示平均向量自身能量的方向构成，98.37% 与 0.72% 则表示相对于专家集合对应子空间能量的聚合保留比例。正交方向的小净贡献描述向量平均后的能量变化，不表示相关任务信息被消除或其作用有害。

四个任务向量范数分别为 B0 70.6387、B1 68.0036、B2 66.8446、B3 67.2015；六组两两余弦均为正，范围为 0.238044–0.616059。Gram 矩阵的全部元素为正，因而可依 Perron–Frobenius 性质将第一系数特征向量取为正分量，四个同号投影与该矩阵结构相符。该符号性质说明存在共同投影方向，不构成关于生成质量变化的机制证据。平均任务向量范数低于四个单独专家向量范数。

![四个任务向量的范数、两两余弦、Gram 能量比例及第一方向投影。](figures/coordinate_redraw_v1/fig_04_expert_geometry.svg)

**图 4｜专家任务向量几何摘要。** 图中显示任务向量范数、两两余弦及平均更新位移；表 5 报告 Gram 方向统计，表 6 汇总等权聚合前后的子空间能量。

### 4.3 逐层矩阵谱摘要

对照全参数 Gram 分解，逐层分析覆盖官方 TaskVector 可合并状态中的 48 个二维张量，对每个矩阵执行完整 float64 奇异值分解。机器可读结果明确定义的跨专家秩一对齐指标为：对同名矩阵的六个专家对分别计算左右首奇异向量绝对余弦的乘积，再取六对均值；随后按模块组报告该指标。Down、Mid、Up 和 Other 组的汇总值依次为 0.0675、0.0967、0.1083 和 0.0519。

本研究的逐层结果限于上述跨专家秩一向量对齐指标。该指标描述同名矩阵领先左右奇异向量在专家间的对齐，不等同于矩阵有效秩，也不直接度量网络功能；它与全参数 Gram 方向属于不同层次的几何量。因此，本文不报告现有机器可读结果无法明确支持的矩阵有效秩或首奇异值能量集中度。

### 4.4 聚合方向与尺度路径

由第 2.2 节可知，固定等权相对权重后的合并路径为 \(\theta(s)=\theta_0+sd\)。记 \(d_{\parallel}=P_1d\)、\(d_{\perp}=(I-P_1)d\)，则

$$
\theta(s)=\theta_0+s d_{\parallel}+s d_{\perp}.
$$

表 6 显示，平均向量自身平方范数的 99.29% 位于第一主方向，而其在正交补空间中保留的净能量约为专家平均正交能量的 0.72%。因此，尺度变化主要沿高度集中的等权平均更新方向调整参数位置，为第 3.2 节观察到的尺度响应提供几何背景；专家相对权重带来的额外收益则由第 5 章的候选评价量化。

全参数 Gram 分解描述专家任务向量之间的全局方向关系，逐层秩一对齐指标描述同名矩阵首奇异向量的跨专家对齐，二者刻画不同层次的参数结构。

## 5 分层合并的性能收益与评价成本

前两节确定了尺度响应及平均合并方向的几何性质。本节使用已有嵌套候选实验，考察先选择尺度、再扩展相对权重时所获得的阶段性收益。

### 5.1 从尺度校准到相对权重调整

一维尺度校准固定四专家的相对权重为等权，候选权重集合为
$$
\mathcal W_{\mathrm{1D}}
=\left\{\frac{s}{4}\boldsymbol{1}:
s\in\{0,0.25,0.5,0.75,1\}\right\}.
$$
第二阶段在五个尺度锚点组成的集合上扩展 12 个有向相对权重转移：
$$
\mathcal W_{\mathrm{transfer}}
=\left\{0.125\boldsymbol{1}
+0.125(e_j-e_i):i\ne j,\quad i,j\in\{0,1,2,3\}\right\},
$$
其中 \(i\) 为权重移出的专家，\(j\) 为接收权重的专家，\(e_i\) 为四维标准基向量。每个转移候选的系数总和为 0.5，且有一个专家的权重为零。17 点集合为
$$
\mathcal W_{17}=\mathcal W_{\mathrm{1D}}\cup\mathcal W_{\mathrm{transfer}}.
$$
因此，第二阶段的候选集合包含全部第一阶段候选，新增部分仅考察选定尺度下的相对权重调整。转移中心来自此前的尺度实验，17 点集合在本次评价前冻结。该嵌套设计用于分析特定扩展路径上的边际收益。

### 5.2 统一探索与确认协议

两个候选集合使用相同的 VainF EMA 基座和四个 20K 时间步专家。探索阶段使用 P50 leading DDIM，每个候选生成 4,992 张图像，batch size 为 16，采用 seed 20261109 的 312 批共同噪声；分别按候选集合内最低 FID-4992 选择赢家。

确认阶段生成 50,000 张图像，采用 seed 20261024 的共同确认噪声 bank。一维赢家复用此前严格匹配模型、采样协议及噪声条件的确认结果；受限多维赢家使用新增确认评价。FID-4992 与 FID-50K 对应筛选和确认两个阶段。

### 5.3 阶段性生成性能收益

| 搜索阶段 | 候选数 | 最佳探索候选 | FID-4992 | 确认权重 | FID-50K |
|---|---:|---|---:|---|---:|
| 全局尺度校准 | 5 | \(s=0.5\) | 10.2471079001 | [0.125, 0.125, 0.125, 0.125] | 5.4089827665 |
| 相对权重扩展 | 17（含前 5 点） | B3→B1 | 10.0848522864 | [0.125, 0.25, 0.125, 0] | 5.2701701240 |

**表 7｜嵌套候选搜索的探索与确认结果。** 两个赢家均采用 P50 leading DDIM 的 50K 确认评价。

尺度校准和相对权重扩展均取得低于 Equal 的确认 FID。为分析不同合并操作的作用，将 Raw、Equal、尺度校准赢家与扩展搜索赢家组织为一条观测性能路径。Raw→Equal 反映采用训练完成的专家进行常规等权合并的收益；Equal→尺度校准反映沿同一方向改变合并位置的收益；尺度校准→相对权重扩展则反映保持系数总量为 0.5 时，新增相对权重候选所获得的边际收益。

| 模型端点 | 全局尺度 | FID-50K | 相对于上一端点的 FID 改善 |
|---|---:|---:|---:|
| Raw | 0 | 7.0927834750 | — |
| Equal | 1.00 | 6.6731304057 | 0.4196530693 |
| 尺度校准赢家 | 0.50 | 5.4089827665 | 1.2641476392 |
| 相对权重扩展赢家 | 0.50 | 5.2701701240 | 0.1388126425 |

**表 8｜从基座到分层合并端点的观测性能路径。** 基于同一 VainF EMA 基座、四专家集合与 P50 协议的已有 FID-50K 结果整理。

令 \(F_E\)、\(F_S\) 与 \(F_W\) 分别为 Equal、尺度校准赢家与权重扩展赢家的确认 FID，则沿指定路径有

$$
\begin{aligned}
\Delta_{\mathrm{scale}} &= F_E-F_S,\\
\Delta_{\mathrm{relative}} &= F_S-F_W,\\
\Delta_{\mathrm{total}} &= F_E-F_W
=\Delta_{\mathrm{scale}}+\Delta_{\mathrm{relative}}.
\end{aligned}
$$

实验中的三项改善量分别为 1.2641476392、0.1388126425 和 1.4029602817。因此，尺度阶段占相对 Equal 的观测改善量约 90.11%，相对权重扩展阶段占约 9.89%。这一结果表明，在当前候选集合内，尺度阶段已获得大部分观测收益，后续相对权重搜索仍有增量价值。该分解依赖指定的候选集合、选择路径与 Equal 参照点，因而用于解释本次分层搜索，而非对全局最优性能进行归因。

### 5.4 固定尺度下的相对权重响应

在 \(s=0.5\) 的等权端点上，12 个有向权重转移分别改变一对专家的相对贡献。定义转移候选相对等权端点的探索差值为

$$
\delta_{i\to j}=F_{4992}(w_{i\to j})-F_{4992}(0.125\boldsymbol{1}).
$$

差值为负表示该候选的探索 FID 低于等权尺度端点。根据附录 B 的完整候选记录计算表 9。

| 移出专家 / 接收专家 | B0 | B1 | B2 | B3 |
|---|---:|---:|---:|---:|
| B0 | — | -0.089195 | +0.052286 | +0.127018 |
| B1 | +0.171907 | — | +0.200620 | +0.347376 |
| B2 | +0.003478 | -0.078692 | — | +0.142597 |
| B3 | -0.073843 | -0.162256 | -0.057242 | — |

**表 9｜固定尺度的有向权重转移响应。** 数值由附录 B 的 FID-4992（六位小数）减去等权尺度端点的 FID-4992 得到。对角线不适用。

12 个新增候选中，5 个降低探索 FID，7 个升高探索 FID。向 B1 转移权重的三个候选均低于等权端点；从 B1 移出权重的三个候选均高于等权端点；从 B3 移出权重的三个候选均低于等权端点。其中 B3→B1 为扩展集合的探索赢家，其 50K 确认 FID 为 5.2701701240。

这一有向响应表揭示了尺度校准之后仍存在的相对权重优化空间，也表明不同转移方向的结果并不对称。这里每次转移的幅度为 0.125，且仅赢家进行了 FID-50K 确认，因此其余方向的排序作为探索阶段的候选诊断。系数总量保持不变并不意味着实际 L2 参数位移也完全相同。

![五个一维候选的专家权重矩阵与十二个权重转移候选的 FID-4992 热图。](figures/coordinate_redraw_v1/fig_05_weight_candidates.svg)

**图 5｜一维尺度锚点与受限相对权重转移。** (a) 五个尺度候选的四专家权重；(b) 十二个有向权重转移的探索 FID。表 9 将相同探索结果表示为相对于等权尺度端点的差值。

### 5.5 评价成本与分层合并选择

每个探索候选的评价量为 4,992 张图像。对于包含 \(N\) 个候选的集合，逻辑探索图像量为 \(C_{\mathrm{exp}}=4,992N\)。若每个集合各确认一个赢家，则完整逻辑评价量为 \(C_{\mathrm{total}}=C_{\mathrm{exp}}+50,000\)。两种评价口径分别描述候选筛选与包含确认的整个评价过程。

| 逻辑评价安排 | 候选数 | 探索图像量 | 确认图像量 | 完整逻辑评价量 | 确认结果 |
|---|---:|---:|---:|---:|---|
| 仅完成五点尺度搜索并确认 | 5 | 24,960 | 50,000 | 74,960 | FID 5.4089827665 |
| 完整 17 点搜索，仅确认最终赢家 | 17 | 84,864 | 50,000 | 134,864 | FID 5.2701701240 |
| 两阶段分别确认各自赢家 | 17（累计） | 84,864 | 100,000 | 184,864 | 5.4089827665 → 5.2701701240 |

**表 10｜三种候选搜索与赢家确认安排的逻辑评价量。** 探索阶段每个候选使用 4,992 张图像；表中不计专家训练及此前确定转移中心的成本。第三行是依据既有候选设计计算的逻辑安排，不代表新增实验。

相比完整 17 点集合，五点集合的逻辑探索图像量减少 \(1-24,960/84,864\approx70.59\%\)；若两种安排各确认一个最终赢家，完整逻辑评价量减少 \(1-74,960/134,864\approx44.42\%\)。在嵌套路径的第二阶段，12 个新增候选需要 59,904 张探索图像，扩展赢家确认另需 50,000 张。若两个阶段的赢家都分别确认，累计评价量为 184,864 张。上述比例使用各自表列评价量作为分母，不代表运行时间、FLOPs 或 GPU 加速倍数。

![一维尺度校准和受限多维搜索的逻辑探索评价量与确认 FID-50K。](figures/coordinate_redraw_v1/fig_06_search_tradeoff.svg)

**图 6｜生成质量与探索评价量。** 横轴为逻辑探索图像量，纵轴为确认 FID-50K；两个离散策略点分别表示五点尺度校准和 17 点受限扩展搜索，水平参考线标示 Equal 基线。

本次历史评价实际复用了四个尺度候选的 19,968 张探索图像及一维赢家的 50K 确认记录。新增评价包括一个尺度候选和 12 个转移候选，共 64,896 张探索图像，以及扩展赢家的 50K 确认。表 10 采用完整候选集合的逻辑口径，便于在不依赖历史缓存的条件下比较搜索安排自身的评价规模。运行时记录与异常见附录 B。

结合性能收益与评价量，本实验给出一种分层合并的选择思路：评价预算有限时，先沿等权合并方向考察尺度；若仍有预算并需要进一步改善生成质量，可在选定尺度下扩展相对权重候选。该思路的依据是本次嵌套搜索中观测到的阶段性收益，而不是同预算搜索算法之间的优劣排序。实际应用中的候选集合、停止位置及确认安排仍需结合评价预算确定。

## 6 综合讨论与结论

### 6.1 专家训练与合并优化的关系

时间步专家训练形成任务向量，合并过程则决定这些向量如何进入最终的单模型。第 3 节显示，即使专家已经训练完成，生成质量仍会随合并位置变化。这一观察也为理解已有训练干预提供了统一视角：局部训练过程的改善、参数更新范数的变化及最终合成模型的生成表现，属于不同的评价环节。

训练组织实验中，Pooled 以单一共享 Student 完成 80K 更新，而基准 DeMe 由四条独立的 20K 训练轨迹组成。Pooled 在 P50 和 corrected P100 的 FID 分别为 8.031946 和 6.798355，高于 DeMe Equal 的 6.673130 和 5.444441。该比较体现了所测独立专家训练与合并方案相对于共享训练方案的生成收益。两种训练组织的完整配置见附录 C。

在线预算分配实验的三个方案均未获得低于对应 Equal 的 FID，而基于既有 checkpoint 前缀的固定总更新数比较获得了较小的 FID 改善。合并后蒸馏在 Raw Student 配对中降低 FID 0.151467，在 EMA Student 配对中增加 FID 0.046904。这些观察体现了训练干预收益对具体训练轨迹、预算配置和学生端点的依赖。

与这些干预相比，尺度校准直接复用训练完成的专家。L2-SP 与 Min-SNR-5 的同尺度结果（表 4）尤其说明，调整训练目标与调整合并位置可以作为不同的优化环节：即便训练目标改变，降低尺度仍可能带来收益。因此，专家训练与合并参数选择适合分别评价，而不应仅以局部训练指标或单个专家的更新范数替代合并模型的生成质量。

### 6.2 研究发现与实践含义

本文的证据链可以归纳为三个相互连接的层次。首先，2×2 对照将专家删除中的构成变化与系数总量变化分离，固定专家的五点尺度响应以及跨条件对照表明训练后合并位置值得独立考察。其次，全参数 Gram 分解发现，平均更新的方向集中程度明显高于专家集合的第一方向能量占比，刻画了等权合并路径的几何特征。最后，在这一固定方向上进行尺度校准、随后增加相对权重候选的嵌套搜索，分别量化了两个阶段的生成收益与评价成本。

对具有共同基座的时间步专家，本文结果提示可以先检查合并尺度，再决定是否进一步调整相对贡献。这种分层组织方式将一维幅度选择与更丰富的相对权重候选分开，使研究者能够根据实际获得的边际性能收益决定下一阶段的评价投入。相对权重搜索仍然有价值；本实验的 B3→B1 赢家即为具体例证。

### 6.3 适用范围与局限

本研究在 CIFAR-10 上开展，完整五点尺度、几何分析及 17 点搜索均采用固定的 VainF EMA 四专家集合。Google non-EMA、L2-SP 和 Min-SNR-5 提供了较小尺度的补充对照，P100 提供了采样协议迁移证据。现有数据尚不覆盖跨数据集、多训练随机种子或不同专家数量的系统验证，因此本文结论针对所测配置和候选集合。

几何分析描述平均合并方向的集中现象，不识别 FID 变化的因果机制。当前平均更新与第一主方向近共线，选择性方向干预与整体缩放难以充分区分，尚未形成具有辨识能力的干预结果。逐层跨专家秩一对齐与全参数 Gram 分解刻画不同层次的结构，前者不能替代对全网功能机制的检验。

17 点搜索旨在量化特定嵌套扩展的边际收益，不等价于完整四维搜索或同预算策略对照。转移中心和一维确认结果来自既有尺度实验；探索与确认使用不同噪声 bank，但确认记录并非独立于全部历史研究决策。主结果报告现有 FID 点估计，未提供独立重复训练或新的确认 bank 下的统计区间。评价成本为候选及逻辑图像量，实际训练干预预算和计时条件见附录 B、C。

### 6.4 结论

本文围绕时间步专家训练后如何选择合并参数，研究了尺度混杂、尺度响应、聚合几何和分层搜索收益。受控比较发现，保留四专家并降低系数总量能够获得优于早期删除 B0 方案的结果；固定专家集合上的五点尺度响应呈非单调关系，且降低尺度的收益在不同基座、采样协议及训练目标的已有对照中均有所体现。全参数 Gram 分析表明，第一主方向占四专家总更新能量的 50.38%，而平均更新在该方向上的平方投影比例达到 99.29%。

在统一评价协议下，五点尺度校准获得受限 17 点搜索相对 Equal 改善量的 90.11%，相对权重扩展进一步降低确认 FID 0.1388。与受限扩展集合相比，尺度集合的逻辑探索评价量和包含一次确认的完整逻辑评价量分别减少 70.59% 和 44.42%。这些发现表明，训练后的合并位置与专家相对贡献均具有可利用的优化空间，并为所测时间步专家的分层合并参数选择提供了实证依据；相关代码、实验记录与论文材料见 [DeMe 项目 GitHub 仓库](https://github.com/HOLY0305/DeMe-Reproduction-and-Analysis-class)。

## 附录 A｜P100 采样索引与同噪声样本

旧版本地 P100 采样实现中，9 个端点的前序索引与采样时间表下一项相差 1。corrected 实现在非终止步采用下一采样时间步，终步使用 final_alpha_cumprod；全部转移均符合修正协议。完整采样协议及修正证据见[采样一致性诊断记录](../../../provenance/P14_master_snapshot/evidence/historical_reports/DEME_EMA_DIAGNOSIS_P11_20261109/验收/02_P100_SAMPLER_CONSISTENCY.md)。

| 当前时间步 \(t\) | legacy \(t_{\mathrm{prev}}\) | corrected \(t_{\mathrm{prev}}\) |
|---:|---:|---:|
| 949 | 939 | 938 |
| 838 | 828 | 827 |
| 727 | 717 | 716 |
| 616 | 606 | 605 |
| 505 | 495 | 494 |
| 394 | 384 | 383 |
| 283 | 273 | 272 |
| 172 | 162 | 161 |
| 61 | 51 | 50 |

![Google non-EMA 与 VainF EMA 基座在 Raw、Equal 及 P100 协议下的 FID 对照。](figures/coordinate_redraw_v1/fig_a1_base_protocol.svg)

**图 A1｜基座与采样协议对照。** P100 legacy 和 corrected 结果分别标示。

![相同初始噪声下 Raw、Equal 与尺度校准模型生成的 CIFAR-10 样本。](figures/fig_a2_same_noise_samples.png)

**图 A2｜同噪声生成样本（32×32 原始分辨率）。** 每个噪声编号对应跨模型配对输出；同一编号下的 Raw、Equal 与尺度校准模型共享初始噪声。

## 附录 B｜17 点候选集合及搜索记录

表 B1 列出受限多维集合内全部五个尺度锚点和十二个权重转移候选的 FID-4992。尺度候选与 12 个转移候选共同构成嵌套的 17 点集合。候选顺序用于识别实验配置，不代表连续参数路径。

| 候选 | \([w_0,w_1,w_2,w_3]\) | FID-4992 | 记录 |
|---|---|---:|---|
| \(s=0\) | [0, 0, 0, 0] | 11.937587 | 复用 |
| \(s=0.25\) | [0.0625, 0.0625, 0.0625, 0.0625] | 10.645058 | 新增 |
| \(s=0.5\) | [0.125, 0.125, 0.125, 0.125] | 10.247108 | 复用 |
| \(s=0.75\) | [0.1875, 0.1875, 0.1875, 0.1875] | 10.583609 | 复用 |
| \(s=1\) | [0.25, 0.25, 0.25, 0.25] | 11.648460 | 复用 |
| B0→B1 | [0, 0.25, 0.125, 0.125] | 10.157913 | 新增 |
| B0→B2 | [0, 0.125, 0.25, 0.125] | 10.299394 | 新增 |
| B0→B3 | [0, 0.125, 0.125, 0.25] | 10.374126 | 新增 |
| B1→B0 | [0.25, 0, 0.125, 0.125] | 10.419015 | 新增 |
| B1→B2 | [0.125, 0, 0.25, 0.125] | 10.447728 | 新增 |
| B1→B3 | [0.125, 0, 0.125, 0.25] | 10.594484 | 新增 |
| B2→B0 | [0.25, 0.125, 0, 0.125] | 10.250586 | 新增 |
| B2→B1 | [0.125, 0.25, 0, 0.125] | 10.168416 | 新增 |
| B2→B3 | [0.125, 0.125, 0, 0.25] | 10.389705 | 新增 |
| B3→B0 | [0.25, 0.125, 0.125, 0] | 10.173265 | 新增 |
| **B3→B1（赢家）** | **[0.125, 0.25, 0.125, 0]** | **10.084852** | **新增；50K 确认** |
| B3→B2 | [0.125, 0.125, 0.25, 0] | 10.189866 | 新增 |

**表 B1｜受限多维集合的候选权重及探索 FID。** 五点一维集合全部包含于本表；其中 \(s=0.5\) 为一维探索赢家，FID-4992 为 10.2471079001。

一维逻辑探索量为 \(5\times4,992=24,960\) 张图像；17 点集合为 \(17\times4,992=84,864\) 张。四个尺度候选（19,968 张）复用匹配记录；原搜索实验新增 13 个候选，共 64,896 张探索图像。一维赢家的 50K 确认复用严格匹配的既有评价，受限多维赢家另新增 50,000 张确认图像。确认评价量与探索评价量分开统计。

### B.1 生成与评价耗时

完整候选实际计时见 [results.csv](../../../evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/data/results.csv)。下表列出两个计时异常候选；评价耗时包括图像生成与 FID 计算。

| 候选 | 图像生成时间（秒） | 总评价时间（秒） |
|---|---:|---:|
| B0→B3 | 63160.147 | 63171.705 |
| B2→B0 | 4432.854 | 4444.119 |

这些为对应运行记录中的时间字段，不是 GPU SM-active 时间。候选评价量仍以逻辑候选数、探索图像量及确认图像量为主，不据异常运行时间估计标准化速度提升。

## 附录 C｜训练干预补充实验

### C.1 训练资源分配与局部效用

在线分支预算分配实验考察是否依据专家局部效用分配训练资源。两个 held-out 噪声与时间步 bank 给出的专家效用排序完全反转，Spearman 秩相关为 −1；离线合并感知排序与在线执行排序也不一致。在线四臂比较 Equal、固定倾斜、局部损失分配和合并感知分配，FID 差按各臂减 Equal 计算，正值表示 FID 较高。

| 在线分配 | 总更新数 | SM-active 秒 | FID-50K | 相对 Equal 差值 | 图像索引配对 bootstrap 95% 区间 |
|---|---:|---:|---:|---:|---|
| Equal | 80,400 | 5,656.03 | 10.731214 | — | — |
| 固定倾斜 | 80,500 | 5,660.27 | 10.748534 | +0.017320 | [−0.005630, +0.040679] |
| 局部损失分配 | 75,700 | 5,581.45 | 10.837488 | +0.106274 | [+0.069813, +0.142374] |
| 合并感知分配 | 56,000 | 5,325.81 | 10.799407 | +0.068193 | [+0.001587, +0.127454] |

**表 C1｜在线预算分配实验的四臂结果。** 区间由 1,000 次成对图像索引 bootstrap 得到，描述固定模型与生成 bank 下的样本抽样波动。各臂更新数和 SM-active 预算不完全相同；三项比较未作多重检验校正。

三种在线预算分配的 FID 均未低于 Equal。固定倾斜的区间包含零，局部损失分配与合并感知分配的区间位于零以上；在当前效用信号和预算规则下，在线分配未转化为生成质量收益。

后验 checkpoint 前缀比较固定四支专家总更新数为 40K，比较 Equal \([10K,10K,10K,10K]\) 与 \([8K,10K,12K,10K]\)。P50 FID-5K 分别为 15.163545 和 15.082217；独立确认的 FID-50K 分别为 10.521880 和 10.470781，差值为 −0.051099。200 次成对图像索引 bootstrap 区间为 [−0.082105,−0.017410]。该比较来自既有训练轨迹上的 checkpoint 前缀，衡量后验训练时长配置差异；它与在线资源分配实验回答不同问题。

该实验四臂的 B0–B3 更新数分别为：Equal [20.1K, 20.1K, 20.1K, 20.1K]；固定倾斜 [18.5K, 20.1K, 21.8K, 20.1K]；局部损失分配 [19.0K, 18.9K, 18.9K, 18.9K]；合并感知分配 [14.5K, 17.5K, 12.0K, 12.0K]。各臂并非严格等更新数或等 SM-active 预算。

### C.2 训练组织方式

Pooled 使用单一共享 Student 完成 80K 次更新，保留 DeMe 的噪声预测与教师一致性目标。每个 microbatch 均匀选择四个时间步区间之一，再按 0.4/0.6 概率从全局范围或所选局部区间采样；四区间等长，因此期望时间步边际分布为全局均匀。独立专家训练的名义总更新数同为 80K，但由四条独立 20K 优化器和学习率轨迹构成。

P50 下 Pooled 的 FID 为 8.031946，DeMe Equal 为 6.673130；corrected P100 下分别为 6.798355 和 5.444441。Pooled 相对 Equal 的 FID 差分别为 +1.358816 和 +1.353914。结果描述当前两种训练组织及其完整优化轨迹；单一 80K 训练与四条 20K 训练在优化器状态和 scheduler 演化上并不逐步等价。

### C.3 参数约束与时间步重加权的补充图示

L2-SP 和 Min-SNR-5 的配置及同尺度 FID 见第 3.4 节。图 C1 汇总这些结果及资源分配、训练组织的相关对照。

![在线预算分配、Pooled 差值、L2-SP 与 Min-SNR-5 的同尺度比较，以及 Min-SNR-5 权重函数。](figures/coordinate_redraw_v1/fig_07_training_interventions.svg)

**图 C1｜训练阶段干预结果。** 在线预算分配区间表示固定生成 bank 上的图像索引 bootstrap 95% 区间；Min-SNR 权重函数由实验 beta schedule 和权重公式计算。

### C.4 合并后知识蒸馏与指标层级

合并后知识蒸馏以教师模型对学生模型的软目标为基础 [18]。本研究按时间步区间将合并 Student 的输入路由至对应专家。路由门控的预检仅有 B3 达到活动条件，未满足至少两个区间的启动标准，因此没有进行该门控配置的性能训练与 FID 评价。

Raw Student 配对实验以 \(s=0.5\) 合并模型为起点，A/B 均训练 2,000 次更新，B 额外加入系数 0.25 的专家蒸馏损失。两组 held-out 单步噪声 MSE 为 0.029187515 和 0.029180393，FID-50K 为 8.250585 和 8.099118，B−A 为 −0.151467。EMA Student 是另一组配对：A/B 均保留基础教师一致性、全局梯度裁剪 1、学习率 \(2\times10^{-6}\) 和相同的 2,000 步数据流；B 额外加入系数 0.25 的路由专家蒸馏，FID 分别为 6.952120 和 6.999024，B−A 为 +0.046904。两组结果分别在各自学生端点内配对报告。

单步 MSE 衡量固定输入和时间步上的噪声预测误差，FID 评价多步反向采样所得图像特征分布，二者对应不同评价环节。图 C2 报告两组独立配对的生成质量结果；路由机制与单步 MSE 诊断分别列于图 C3、C4。

![Raw Student 与 EMA Student 的配对 ΔFID（B−A），每行标注 A/B 的真实 FID。](figures/coordinate_redraw_v1/fig_08b_kd_fid.svg)

**图 C2｜两组知识蒸馏配对的 FID 差值。** 横轴为 ΔFID（B−A），负值表示 B 组 FID 较低；每行标注对应的 A/B FID。Raw Student 与 EMA Student 分别在各自端点内比较。

Raw Student A/B 均从 \(s=0.5\) 合并模型初始化并训练 2,000 次更新；B 额外加入 \(0.25L_{\mathrm{KD}}\)，学习率为 \(2\times10^{-5}\)，时间步全局独立采样。EMA Student A/B 均训练 2,000 次更新、学习率 \(2\times10^{-6}\)，使用基础教师一致性和全局梯度裁剪 1；B 另加入系数 0.25 的路由专家蒸馏。两组结果分别在各自 A/B 配对内比较。

![合并后按时间步区间选择教师专家的知识蒸馏路由机制。](figures/fig_c1_kd_routing.svg)

**图 C3｜时间步路由的合并后蒸馏机制。** 当前时间步决定参与蒸馏的专家分支。

![Raw Student 单步 MSE 与参考值。](figures/coordinate_redraw_v1/fig_c2_kd_mse.svg)

**图 C4｜单步噪声预测 MSE。** 数值为固定输入上的 held-out MSE，反映单步预测误差。

## 附录 D｜证据与数据来源

表 2 的系数控制结果见[完整复现实验结果](../../../docs/experiments/00_reproduction/P14_full_results.md)；五点尺度曲线见[P20 最终报告](../../../docs/experiments/08_p20_scale/P20_FINAL_REPORT.md)及[尺度结果数据](../../../data/stages/p20_final/data/p20_fid_scale_curve.csv)；P100 索引修正见[采样一致性诊断记录](../../../provenance/P14_master_snapshot/evidence/historical_reports/DEME_EMA_DIAGNOSIS_P11_20261109/验收/02_P100_SAMPLER_CONSISTENCY.md)。任务向量几何统计依据[已核实的几何报告](../../../evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/evidence/reused/accepted_E1_report.md)和[机器可读几何结果](../../../evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/evidence/reused/accepted_E1_machine_results.json)。搜索结果、确认及成本数据见[最终搜索结果](../../../evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/02_E3最终结果与结论.md)、[results.csv](../../../evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/data/results.csv)、[confirmations.csv](../../../evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/data/confirmations.csv) 和 [search_cost_summary.csv](../../../evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/data/search_cost_summary.csv)。

训练干预的配置及结果分别见[在线预算分配记录](../../../docs/experiments/03_ma_ba/early_budget_allocation.md)、[Pooled 训练与 FID 记录](../../../docs/experiments/04_pooled/P12_training.md)、[L2-SP 方法、训练与 FID 记录](../../../docs/experiments/05_l2sp/P13_fid.md)、[Min-SNR 方法、训练与 FID 记录](../../../docs/experiments/06_minsnr/P15_fid.md)、[Raw Student 蒸馏结果](../../../docs/experiments/07_expert_kd/P17_fid.md)及[EMA Student 蒸馏结果](../../../docs/experiments/07_expert_kd/P19_fid.md)；路由预检条件见[P16 记录](../../../docs/experiments/07_expert_kd/P16_gate.md)。论文复用的既有图件和绘图 CSV 来源为 [论文图件目录](figures/coordinate_redraw_v1/) 与 [表格目录](figures/coordinate_redraw_v1/data/)。

## 参考文献

[1] Ma, Qianli; Ning, Xuefei; Liu, Dongrui; Niu, Li; Zhang, Linfeng. “Decouple-Then-Merge: Finetune Diffusion Models as Multi-Task Learning.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 23281–23291 (2025)*. https://openaccess.thecvf.com/content/CVPR2025/html/Ma_Decouple-Then-Merge_Finetune_Diffusion_Models_as_Multi-Task_Learning_CVPR_2025_paper.html

[2] Ho, Jonathan; Jain, Ajay N.; Abbeel, Pieter. “Denoising Diffusion Probabilistic Models.” *Advances in Neural Information Processing Systems, vol. 33 (2020)*. https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html

[3] Song, Jiaming; Meng, Chenlin; Ermon, Stefano. “Denoising Diffusion Implicit Models.” *International Conference on Learning Representations (2021)*. https://arxiv.org/abs/2010.02502

[4] Karras, Tero; Aittala, Miika; Aila, Timo; Laine, Samuli. “Elucidating the Design Space of Diffusion-Based Generative Models.” *Advances in Neural Information Processing Systems, vol. 35 (2022)*. https://proceedings.neurips.cc/paper_files/paper/2022/hash/a98846e9d9cc01cfb87eb694d946ce6b-Abstract-Conference.html

[5] Karras, Tero; Aittala, Miika; Lehtinen, Jaakko; Hellsten, Janne; Aila, Timo; Laine, Samuli. “Analyzing and Improving the Training Dynamics of Diffusion Models.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 24174–24184 (2024)*. https://doi.org/10.1109/CVPR52733.2024.02282

[6] Hang, Tiankai; Gu, Shuyang; Li, Chen; Bao, Jianmin; Chen, Dong; Hu, Han; Geng, Xin; Guo, Baining. “Efficient Diffusion Training via Min-SNR Weighting Strategy.” *Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 7441–7451 (2023)*. https://openaccess.thecvf.com/content/ICCV2023/html/Hang_Efficient_Diffusion_Training_via_Min-SNR_Weighting_Strategy_ICCV_2023_paper.html

[7] Ilharco, Gabriel; Ribeiro, Marco Tulio; Wortsman, Mitchell; Gururangan, Suchin; Schmidt, Ludwig; Hajishirzi, Hannaneh; Farhadi, Ali. “Editing Models with Task Arithmetic.” *International Conference on Learning Representations (2023)*. https://arxiv.org/abs/2212.04089

[8] Wortsman, Mitchell; Ilharco, Gabriel; Gadre, Samir Ya; Roelofs, Rebecca; Gontijo-Lopes, Raphael; Morcos, Ari S.; Namkoong, Hongseok; Farhadi, Ali; Carmon, Yair; Kornblith, Simon; Schmidt, Ludwig. “Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy without Increasing Inference Time.” *Proceedings of the 39th International Conference on Machine Learning, Proceedings of Machine Learning Research, vol. 162, pp. 23965–23998 (2022)*. https://proceedings.mlr.press/v162/wortsman22a.html

[9] Yadav, Prateek; Tam, Derek; Choshen, Leshem; Raffel, Colin A.; Bansal, Mohit. “TIES-Merging: Resolving Interference When Merging Models.” *Advances in Neural Information Processing Systems, vol. 36 (2023)*. https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html

[10] Biggs, Benjamin J.; Seshadri, Arjun; Zou, Yang; Jain, Achin; Golatkar, Aditya; Xie, Yusheng; Achille, Alessandro; Swaminathan, Ashwin; Soatto, Stefano. “Diffusion Soup: Model Merging for Text-to-Image Diffusion Models.” *Computer Vision -- ECCV 2024, Lecture Notes in Computer Science, vol. 15121, pp. 257–274 (2024)*. https://doi.org/10.1007/978-3-031-73036-8_15

[11] Gargiulo, Antonio Andrea; Crisostomi, Donato; Bucarelli, Maria Sofia; Scardapane, Simone; Silvestri, Fabrizio; Rodolà, Emanuele. “Task Singular Vectors: Reducing Task Interference in Model Merging.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 18695–18705 (2025)*. https://openaccess.thecvf.com/content/CVPR2025/html/Gargiulo_Task_Singular_Vectors_Reducing_Task_Interference_in_Model_Merging_CVPR_2025_paper.html

[12] Li, Yayuan; Peng, Ze; Zhang, Jian; Guo, Jintao; Duan, Yue; Shi, Yinghuan. “When Shared Knowledge Hurts: Spectral Over-Accumulation in Model Merging.” *Proceedings of the 43rd International Conference on Machine Learning, Proceedings of Machine Learning Research, vol. 306, pp. 69355–69375 (2026)*. https://proceedings.mlr.press/v306/li26ep.html

[13] Li, Yayuan; Zhang, Jian; Guo, Jintao; Cheng, Zihan; Qi, Lei; Shi, Yinghuan; Gao, Yang. “MAGIC: Achieving Superior Model Merging via Magnitude Calibration.” *Preprint (2025)*. https://arxiv.org/abs/2512.19320

[14] Shah, Viraj; Pokle, Ashwini; Milanfar, Peyman; Delbracio, Mauricio; Talebi, Hossein. “OptIMerge: Optimization-Based Merging of Diffusion Models.” *Preprint (2026)*. https://arxiv.org/abs/2611.07543

[15] Li, Xuhong; Grandvalet, Yves; Davoine, Franck. “Explicit Inductive Bias for Transfer Learning with Convolutional Networks.” *Proceedings of the 35th International Conference on Machine Learning, Proceedings of Machine Learning Research, vol. 80, pp. 2825–2834 (2018)*. https://proceedings.mlr.press/v80/li18a.html

[16] Heusel, Martin; Ramsauer, Hubert; Unterthiner, Thomas; Nessler, Bernhard; Hochreiter, Sepp. “GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.” *Advances in Neural Information Processing Systems, vol. 30 (2017)*. https://proceedings.neurips.cc/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html

[17] Parmar, Gaurav; Zhang, Richard; Zhu, Jun-Yan. “On Aliased Resizing and Surprising Subtleties in GAN Evaluation.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 11410–11420 (2022)*. https://openaccess.thecvf.com/content/CVPR2022/html/Parmar_On_Aliased_Resizing_and_Surprising_Subtleties_in_GAN_Evaluation_CVPR_2022_paper.html

[18] Hinton, Geoffrey; Vinyals, Oriol; Dean, Jeff. “Distilling the Knowledge in a Neural Network.” *预印本 (2015)*. https://arxiv.org/abs/1503.02531
