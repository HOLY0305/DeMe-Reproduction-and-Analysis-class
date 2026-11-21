# DeMe 零基础完整学习指南

## 1. 先用一句话理解 DeMe

扩散模型在不同去噪阶段面对的任务并不完全一样：有的 timestep 主要要恢复粗略结构，有的更偏向细节。DeMe 把 0 到 999 的训练 timestep 切成四段，分别从同一个预训练模型出发微调四个专家，然后把每个专家相对原模型学到的参数变化加起来，形成一个合并模型。

可以把它想成：四位同学从同一本讲义出发，各自练习题目的一段；最后不把四本答案直接平均，而是把每人相对于原讲义新增的解题改动，按比例叠加回原讲义。这些“新增改动”就是 Task Vector。

论文的核心动机是避免一个共享 U-Net 同时处理全部 timestep 时发生负迁移或梯度冲突。论文加入三项机制：分支专门化、Consistency Loss、Channel-wise Projection；训练后用 Task Vector 合并。方法及公式见 [DeMe 论文](https://arxiv.org/html/2410.06664v2)。

## 2. 扩散模型到底在学什么

### 2.1 从真实图片到带噪图片

训练样本是一张 CIFAR-10 图片。读入后先转 RGB、缩放/裁成 32×32、转成张量并归一化到大致 [-1,1]。单张图片形状为 3×32×32；若微批量为 16，则张量形状为 16×3×32×32。

给每张图片抽一份同形状高斯噪声 epsilon，并抽一个整数 timestep t。DDPM 的前向加噪可直接写为：

    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

x_0 是干净图，x_t 是第 t 步的带噪图，alpha_bar_t 是噪声 schedule 中由 0 到 t 累积得到的信号保留比例。t 越大，通常信号越少、噪声越多。

真实训练代码调用固定 Diffusers 的 DDPMScheduler.add_noise(clean_images, noise, timesteps)，位于 [full trainer 第 921–923 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L921)。具体 schedule 为 1000 步 linear beta，beta_start=0.0001、beta_end=0.02，模型预测 epsilon。

### 2.2 U-Net 的工作

U-Net 输入带噪图片 x_t 和 timestep t，输出与噪声同形状的预测 epsilon_hat。对 CIFAR-10，输出也为 B×3×32×32。输入 timestep 通过时间嵌入告诉 U-Net 当前噪声等级。

最简单的 DDPM 训练目标是让预测噪声接近实际添加的噪声：

    L_denoise = E[ || epsilon - epsilon_theta(x_t, t) ||^2 ]

本地 full trainer 的 epsilon 分支在 [train_unconditional_deme_full.py 第 949–961 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L949)。

### 2.3 为什么预测噪声就能生成图片

训练时我们知道加进去的噪声 epsilon，所以能监督 U-Net。生成时没有原始图片，只有随机高斯噪声；模型逐步估计当前噪声并由反向更新式去掉一部分。许多小步之后，随机噪声变成一张图片。

## 3. DeMe 的四个 timestep 专家

### 3.1 时间段怎样划分

本地 CIFAR 设置将 1000 个训练 timestep 分成四段，区间左闭右开：

| 分支 | 局部 timestep |
|---|---|
| B0 | [0,250) |
| B1 | [250,500) |
| B2 | [500,750) |
| B3 | [750,1000) |

每个分支都从完全相同的 Google DDPM CIFAR checkpoint 初始化。不要把 B1 的输出模型拿来初始化 B2；否则最后四个差分就不再是同一出发点上的专门化方向。

### 3.2 Probabilistic Sampling 不是“每张图独立掷硬币”

代码每个 DataLoader 微批量只调用一次 random.random()：概率 p=0.4 选全局 timestep 范围 [0,1000)，概率 0.6 选当前分支自己的局部范围。例如 B0 的局部范围是 [0,250)。随后在被选的范围中生成一组 timestep，并把互补 timestep 一起放入 batch，以减少采样集中在区间单侧的偏斜。代码在 [full trainer 第 909–918 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L909)。

因此，p=0.4 表示“一个微批量进入 global mode 的概率”，不是“每个图片有 40% 概率独立 global”。在全参数训练中，一个微批量是 16 张图；梯度累积的 4 个微批量分别抽门控方式，所以一个有效 batch 内 global 微批量数量会浮动。

若假设局部与全局模式中的 timestep 均匀，某个属于本分支的 timestep 每张图的边际概率约为：

    0.4/1000 + 0.6/250 = 0.0028

分支外的一个 timestep 概率约为：

    0.4/1000 = 0.0004

也就是本分支时间段中的任意 timestep 平均约被抽到 7 倍频率。互补采样保证大致对称，但并不改变“本区间多见、全区间仍偶尔覆盖”的意图。

**小例子：**B0 的 micro-batch 进入局部模式时，代码从 0 到 249 抽 t，并配上 249−t；进入 global 模式时，从 0 到 999 抽 t，并配上 999−t。训练 B0 并不是永远看不到 t=700；它约有 40% 微批量仍覆盖整个时间轴。

### 3.3 Consistency Loss 和冻结 Teacher

每个分支有两张逻辑模型：

- Teacher：原始预训练 U-Net，始终冻结、eval，并在 no_grad 下前向。
- Student：从同一预训练权重初始化，加入身份初始化的 projection，然后按本实验类型更新 adapter-only 或完整 U-Net。

Teacher 和 Student 读同一个 noisy_images 与 timesteps。Consistency 项是两者最终噪声预测的均方误差：

    L_consistency = mean((epsilon_student - epsilon_teacher)^2)

本地总损失是 L_denoise + L_consistency，没有额外乘一个损失权重；实现见 [full trainer 第 933–963 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L933) 和 [teacher no-grad helper](../../P06_20261020_01/source/patched/deme_contracts.py#L63)。

Student 同时收到两项梯度：一项推动预测接近真实加入噪声，另一项限制偏离原始 Teacher。Teacher 参数没有梯度，也不由优化器更新。这里的“Consistency”不是让 Student 对相邻两个 timestep 的输出彼此一致，而是让特定输入下 Student 的输出不要过度偏离原始模型。

**小例子：**若某像素真实噪声是 0.2、Student 预测 0.4、Teacher 预测 0.3，那么去噪 MSE 对该像素贡献 (0.4−0.2)^2，Consistency 对该像素贡献 (0.4−0.3)^2。两个目标都回传到 Student；Teacher 的 0.3 是固定参照。

## 4. Channel-wise Projection 是什么

论文的 Channel-wise Projection 是加在 U-Net 特征通道维度上的一个可训练线性映射。某层特征 F 的形状是 B×C×H×W；对每个像素位置，把 C 个通道向量乘一个 C×C 矩阵 W。矩阵从单位矩阵开始初始化，因此训练刚开始时该层近似恒等变换，不会突然破坏预训练功能。

当前 CIFAR 补丁在每个 projection 位置使用无 bias 的 1×1 Conv2d(C,C)。卷积核的两个空间维是 1×1，参数数目就是 C²。实际插入逻辑位于 [unet_2d.py 第 223–249 行](../../P06_20261020_01/source/patched/diffusers/models/unet_2d.py#L223)，forward 调用在 [第 311–359 行](../../P06_20261020_01/source/patched/diffusers/models/unet_2d.py#L311)。

该 CIFAR U-Net 有四个 down block、一个 mid block、四个 up block。带 skip_conv 的 block 不插 projection，其余共 9 个：2 个 128 通道、7 个 256 通道。因此：

    2 × 128² + 7 × 256² = 491,520 个 projection 参数

这不是低秩 LoRA。命令行沿用历史名称 --add_lora_layer，但本地真实模块是 full-rank 的通道映射矩阵。原论文补充材料报告 Full DeMe 36.80M，而本地 CIFAR 结构为 U-Net 35,746,307 + projection 491,520 = 36,237,827（36.24M）。公开资料没有确认 CIFAR 论文版本的具体 projection 层位；本地 9 层是实测可运行的 CIFAR-adapted 实现，不为凑 36.80M 臆加层。参见 [Projection 结构收口表](../../DEME_REPRO_CLOSURE_20261104/01_REPRODUCTION_CLOSURE.md)。

**小例子：**若 C=2，1×1 projection 有一个 2×2 矩阵，共 4 个权重。初始为 [[1,0],[0,1]]，输入通道 [a,b] 开始仍输出 [a,b]。微调后若矩阵变成 [[1.1,0.1],[-0.1,0.9]]，第一输出通道会混合少量第二输入通道。

## 5. Adapter-only 与 Full-finetuning 的区别

Adapter-only 实验里，U-Net 原有约 35.75M 参数设置为 requires_grad=False，仅 9 个 projection 的 491,520 个权重参与优化。它显存更省、改动范围小，但不是完整微调。

Full-finetuning 实验保留这 9 个 projection，同时让 U-Net 主干全部 trainable，总计 36,237,827 个参数。full trainer 只有在启用 --add_lora_layer 且没有 --full_unet_finetune 时才冻结主干；正式命令同时传这两个 flag，因此主干保持可训练。实现见 [train_unconditional_deme_full.py 第 554–571 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L554)。训练器会输出 trainable_parameters.txt，并记录首个反向传播中的非零梯度及首个成功更新变化的张量。

两种结果不能只以 FID 差异归因于“训练参数量”这个单因素，因为它们的 LR scheduler、warmup、训练随机种子记录也不同。台账见 [04_DEME_完整实验结果与科研结论.md](04_DEME_完整实验结果与科研结论.md)。

## 6. Optimizer、梯度累积和 EMA

Full run 的有效 batch 是 64，但单次前向只放 16 张图片：4 个 micro-batch 梯度累积后再完成一次 optimizer update。有效 batch 64 描述的是一次参数更新汇总了多少训练图片，不是一次显存里同时放了 64 张。

实际配置：AdamW，LR 2e-4，betas 默认 0.95/0.999，weight decay 1e-6，epsilon 1e-8；Cosine scheduler、500 warmup；FP32。论文明确的核心表列出 20K、batch64、LR2e-4、p=.4；cosine 和 500 warmup 是本地运行配置，不应说成论文已明确要求。

EMA（Exponential Moving Average）是训练权重的平滑副本：

    theta_ema <- decay × theta_ema + (1−decay) × theta_current

它能减轻相邻更新的抖动。代码用动态 warmup decay，训练时每次真实 optimizer update 后调用 EMA；保存时把 EMA 临时拷入模型 state_dict，之后恢复在线 Student。详见 [full trainer 第 583–594 行和第 1002–1045 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L583)。

**更新次数的例子：**micro-batch 16 做一次 forward/backward 只积累梯度；第 1、2、3 个 micro-batch 后还没有完成一次有效更新。第 4 个 micro-batch 累积到 64 张图后，Accelerate 执行 optimizer.step，此时 global_step 才加一，EMA 才更新一次。

## 7. Task Vector 与参数合并

设共同起点参数为 theta_0，第 i 个分支训练结果为 theta_i，则该分支的 Task Vector 为：

    tau_i = theta_i - theta_0

合并公式是：

    theta_merge = theta_0 + sum_i(w_i × tau_i)

同一出发点非常关键：如果每个分支从别的分支继续训练，那么 theta_i−theta_0 的含义不再是“从统一预训练模型学来的某段 timestep 调整”。

**手算玩具例子：**假设只有一个标量权重，基础值为 2；四分支结束后分别为 2.1、1.8、2.3、2.2，于是四个 Task Vector 是 +0.1、−0.2、+0.3、+0.2。等权 w=0.25 时，合并值是：

    2 + 0.25×0.1 + 0.25×(−0.2) + 0.25×0.3 + 0.25×0.2 = 2.10

真实模型把这一步逐个应用于三千多万个参数张量元素。TaskVector 会检查四模型键、形状和 dtype 一致，忽略 int64/uint8 buffer，然后将 Task Vector 相加并 strict-load 回模型。实现见 [task_vectors.py 第 29–115 行](../../P06_20261020_01/source/patched/task_vectors.py#L29) 和 [merge.py 第 25–61 行](../../P06_20261020_01/source/patched/merge.py#L25)。

合并权重既决定分支相对比例，也决定 Task Vector 总幅度。例如 `[0.25,0.25,0.25,0.25]` 总和 1；`[0,0.25,0.25,0.25]` 总和 0.75。后者不是只“删掉 B0”，也整体减小了专家改动幅度。P5 后来用 `[0.1875]*4` 做总和同为 0.75 的均匀缩放对照。

## 8. 从随机噪声到 FID

### 8.1 DDIM 推理

评估器将合并 U-Net 和预训练 scheduler 组成 DDIMPipeline，从随机 latent 开始。latent 为 batch×3×32×32 高斯噪声。每一步 U-Net 根据 x_t,t 预测 epsilon；DDIM 根据 scheduler 累积 alpha 推算较干净的 x0 估计和下一低噪声 latent。50 步把 1000 个训练步稀疏地走完。已核实的步序为 980、960、…、20、0，eta=0 时更新是确定性的。scheduler 配置包含 linear beta、epsilon prediction、clip_sample=true。

局部生成器每个 batch 使用 seed+batch_index 构造初始随机数；本地正式 FID 使用 batch16、输出 PIL RGB 32×32 PNG。生成入口见 [evaluate_and_merge.py 第 181–239 行](../../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py#L181)。

**简单类比：**DDPM 像让人从满是噪点的图片开始，每次只擦掉一小部分；DDIM 用更少的跳步在相同噪声时间轴上做更新。U-Net 每一步给出“应该擦掉的噪声”，scheduler 决定按多少比例擦。

### 8.2 FID 为什么需要两组图

FID 不逐张比较“生成图 A 对真实图 A”。它用 InceptionV3 将真实、生成图片各转换为 2048 维特征，分别计算均值和协方差，再计算两组高斯分布间的 Fréchet 距离：

    FID = ||mu_real - mu_gen||² + Tr(Sigma_real + Sigma_gen - 2 × sqrt(Sigma_real Sigma_gen))

数值越低，两个特征分布越接近。我们本地的 reference 是 CIFAR-10 train 50,000 张图片用 pytorch-fid 0.3.0 生成的 pool3 统计；生成端正式评估也是 50,000 张，Inception pool3 2048D。具体实现见 [evaluate_and_merge.py 第 124–176 行](../../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py#L124)。

真实 reference、生成数量、Inception 预处理、图像保存方式都能影响 FID，所以 9.151351 是一个固定本地协议下的结果。论文报告 3.51，但其 CIFAR reference 来源和完整 preprocessing 没有足够材料证明与本地完全相同。

## 9. 三个从头到尾的例子

### 实例一：一个 Full run micro-batch 如何训练 B0

1. DataLoader 取 16 张 RGB 32×32 CIFAR 图片。转 tensor 后形状为 16×3×32×32；Normalize 把 [0,1] 映射到约 [-1,1]。代码见 [数据变换和 DataLoader 第 655–683 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L655)。
2. 生成同形状高斯噪声 epsilon；micro-batch 从 global 或 B0 local timestep 范围抽 t。B0 范围为 [0,250)。
3. Scheduler 按 alpha_bar_t 公式构造 x_t。x_t 仍是 16×3×32×32。
4. Student U-Net 读 x_t 与 t，输出预测 epsilon_student 和中间特征。其输入输出通道维都为 3；内部 block channel 为 128/256。
5. 冻结 Teacher 对同一个 x_t,t 输出 epsilon_teacher。Teacher 在 no_grad 中，不产生参数梯度。
6. 计算去噪 MSE `MSE(epsilon_student, epsilon_added)` 和一致性 MSE `MSE(epsilon_student, epsilon_teacher)`，两项相加。
7. 反向传播，将 Student U-Net 主干和九个 projection 的梯度累积到参数上。
8. 完成 4 个 micro-batch 后，以有效 batch 64 执行一次 AdamW 更新；scheduler 和 EMA 都按有效更新步推进。
9. 每 1000 个有效更新保存 Accelerator 状态，并另写 EMA 后的 U-Net 权重；每支最后到 20,000 更新。

这里有两套常被混淆的“样本数”：micro-batch=16 是每次显存中的图片数；effective batch=64 是一次参数更新前汇总的图片数。

### 实例二：从四个 Checkpoint 合成一个模型

1. 载入同一个 `google/ddpm-cifar10-32` 基础 U-Net，并加上同样结构与身份初始化的九层 projection。
2. 载入 B0/B1/B2/B3 的 EMA Checkpoint；训练配置、模型键、张量 shape 都必须兼容。
3. 对每个浮点 state 项做 `theta_i - theta_0`，得到四份 delta。
4. 对每份 delta 乘系数，然后逐元素求和，加回 theta_0。
5. Strict-load 合并结果并保存。正式全参数等权合并公式误差最大约 4.77e-7，属于浮点数重排误差。
6. 不同 w 会改变合并方向和幅度，因此生成分布与 FID 会变；FID 搜索是在固定 5K 校准图上选候选，最后另用 50K 图报告质量。

小例子见第 7 节；真实参数、权重和候选 FID 见 [实验结果表](04_DEME_完整实验结果与科研结论.md)。

### 实例三：从 latent 走到本地 P5 FID 9.151351

1. 从已经训练的四个全参数 EMA checkpoint 计算 Task Vector。
2. P5 候选 Scale-matched 使用 `[0.1875,0.1875,0.1875,0.1875]`，总系数和为 0.75；生成 merged model 文件。
3. 用固定 50-step DDIM 和 seed 20261024 生成 50,000 张 32×32 RGB PNG；P5 新候选与 Equal、Selected 共享同一批初始 noise bank。
4. InceptionV3 pool3 把 50K 生成图提成 50K×2048 特征。真实侧复用 CIFAR train 50K 的 2048D 均值和协方差。
5. 用 PyTorch-FID 的 Fréchet 距离计算结果 9.151351。Equal 同 bank 是 9.640909，所以这组固定模型、固定生成 bank 下低 0.489558；它不包含独立训练 seed 方差。
6. P5 不重新训练，也不重新下载数据；结果来自一个全参数训练轨迹及后处理合并系数。

## 10. 读论文结果时必须分开的三件事

- **方法是否按主要机制实现：**四 timestep 分支、p=.4 probabilistic sampling、teacher consistency、channel-wise projections、全参数训练和 Task Vector merge 已在本地真实运行。
- **实现是否和论文逐细节相同：**CIFAR projection 层位/参数仍有差异边界；cosine/500 warmup 是本地配置而论文细节没有同样明确；论文 FID reference 也未完全公开。
- **数值是否复现论文：**论文报告 FID 3.51；本地全参数 equal 9.640909，系数搜索候选 9.237117，P5 scale 9.151351。不能声称数值复现。原始 DDPM 本地 FID13.363528 对论文表4.42的差距尚无已证实根因。

