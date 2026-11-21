# DeMe-P16：合并后时间步专家蒸馏（TEG-MD）一次性验证与受控训练任务书

**执行者**：服务器端 Luna Max（Linux V100）。  
**任务性质**：预先固定方案的机制验证 → 条件成立后自动完成两条受控训练 → 正式评价 → 证据交接。  
**绝对要求**：一次执行到底，不为提高 FID 而改配置，不擅自开启后续 P17。  
**项目根目录**：`/raid/huanghonglin/workspace/Generative`。  
**新产物目录**：`deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118/`。  
**验证 GPU**：仅使用已授权 `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`（Tesla V100-SXM2-32GB）；遵守共享资源规则。

---

## 0. 任务声明与科研定位

目标不是泛化地“在 DeMe 上加知识蒸馏”，而是验证一个具体的**合并后、按 timestep 选择专门专家、对最终单模型进行输出蒸馏的训练策略**，暂命名为 **TEG-MD（Timestep-Expert-Guided Merge Distillation）**。

- 原始 DeMe（CVPR 2025）训练阶段已经使用 Teacher Consistency Loss；不能写“首次在 DeMe 上引入知识蒸馏”。
- 模型合并 + 蒸馏也存在先行工作，如 ProDistill（ICML 2025）；不能仅凭本任务自称“全球首创”。
- 本实验的具体设计是：以固定 P11 **EMA DeMe s=0.5** 单模型为 Student 初始权重，以同一 P10 训练轨迹的四支 EMA timestep 专家为冻结 Teacher；只在事先指定的、诊断证明有价值的 timestep 区间应用专家输出蒸馏；与**相同初始化、相同数据顺序、相同 2K 更新预算**的普通继续微调比较。
- 如果 B 在同协议下同时优于历史未继续训练的 DeMe 与继续微调 A，可称“当前设置下观察到训练型方法的性能增益”；如优势极小或仅单 seed，不能写成统计显著、普遍稳定或文献首创。
- 本任务不是保证成功的优化搜索，结果可能为正、为负或未通过机制门槛。三种结果都要交付。

### 0.1 本轮允许的最大学术计算预算

| 部分 | 预算上限 | 说明 |
|---|---:|---|
| 机制诊断 | 固定 512 张 CIFAR-10 test 图像，每张 2 个固定噪声实例 | 不更新模型；四个区间各 128 张，共 1,024 个噪声样本 |
| 正式训练 A | 2,000 optimizer updates | 普通继续微调，**不加蒸馏** |
| 正式训练 B | 2,000 optimizer updates | 原始噪声 MSE + 固定权重专家蒸馏 |
| 正式 FID-50K | 2 次 | A、B 各一次，P50；**仅在门槛通过且训练完成时** |
| 历史模型 FID | 0 次重跑 | 复用原始 DeMe s=0.5 的 P50 `5.4089827665` |
| 超参搜索 / 中间 FID / 新 seed | 0 | 禁止 |

**预检或明确技术故障可进行有限、必要的调试**；不得用低 FID 作为更改参数、重训或新增评价的理由。训练两条轨迹总计最多 **4K 正式 optimizer updates**。预检最多各 3 个逻辑更新，并明确与正式训练分离。

---

## 1. 输入资产：先做身份核对，不猜路径

### 1.1 基座和 Student

- VainF EMA 预训练基座：
  `deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/`
- 该基座 U-Net checkpoint 的历史 SHA256：
  `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`
- **Student 唯一初始化模型**：P11 合并后的 EMA DeMe `s=0.5`：
  `deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin`
- Student 权重文件历史 SHA256：
  `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`
- Student 历史 P50 leading DDIM FID-50K：**`5.4089827665`**；P100 corrected：`4.4886572043`，本轮不重新评价 P100。
- 合并权重为 `[0.125, 0.125, 0.125, 0.125]`，四支来自 **P10 VainF EMA**，不可误用 P15 Min-SNR 或 P13 L2-SP 的专家。

Student 加载应使用已验证的 P11/P15 合并模型加载方法（历史 P15 wrapper 对 merge checkpoint 采用 `torch.load(..., map_location='cpu')` 取得完整 U-Net 实例）。必须保留该实例的完整模型架构；不能把包含 Projection 的模型随意替换为普通无适配器的 U-Net，也不能再次 `add_adapters()` 导致重复插入。

### 1.2 四支 Teacher（最关键的防错点）

必须**仅使用原始 P10 EMA Full DeMe** 的四支、各 20K、最终模型 EMA checkpoint。

已知原始训练目录候选：
`deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/branch_00/` 至 `branch_03/`。

该目录是否与实际 `checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin` 一致，要依照真实 `command.txt`、`status.txt`、P10 验收索引和文件树核实，**不得猜路径或使用随机类似文件**。核验每一支最终更新数为 20K，保存准确实际路径及文件 SHA256。

Teacher 的 EMA checkpoint 可能是 `state_dict`，而 Student 是 `torch.save` 的完整 U-Net 对象。这两种序列化格式不能直接互换：

1. 使用 **P10 实际的模型构造代码**从 VainF EMA base 构造与专家一致的 U-Net，并插入原训练的九层 Projection（如 `add_adapters()`）。
2. 读取每个专家 `checkpoint-20000/unet_ema_lora/` 下的最终 EMA 权重；必要时从 `nn.Module` 提取 `state_dict`。
3. 严格加载：`load_state_dict(..., strict=True)`，不能静默忽略 missing/unexpected keys；核对 Tensor key、shape、dtype。
4. 四支教师都设置 `eval()` 且参数 `requires_grad=False`，所有 Teacher 前向放在 `torch.no_grad()` 内。
5. 专家 B0/B1/B2/B3 对应区间恰好为 `[0,250)`、`[250,500)`、`[500,750)`、`[750,1000)`，检查无重叠或空缺。
6. 记录 Teacher checkpoint SHA256、模型构造器源码 SHA256、模型参数数目与检查结果。
7. Teacher 前向得到 `epsilon` 预测，与 Student 的 `(batch,3,32,32)` 对应；如果原代码有模型输出对象，显式提取 `.sample`。不得使用中间 feature 或错误的预测目标冒充 epsilon。

**若原始四支 Teacher 的身份、加载、输出语义、严格 key/shape 核对任一无法通过：立即停止，不训练。** 不允许用 P15/P13 专家替代或改成四支“合并后模型”。

### 1.3 已有执行代码与采样协议

- P10 正式 EMA Full DeMe trainer 作为数据管线、UNet 构造及 DDPM noise schedule 的事实来源：
  `deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py` 及 P10 实际配置。
- P11 P50 历史评价执行器：
  `deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_sampling.py`。
- P15 的 P50 包装器可用作严格模型加载的参考：
  `deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/scripts/run_p15_minsnr5_p50.py`。
- 必须核对实际环境路径、依赖、脚本 hash，使用当前运行成功过的 P50 leading 50-step DDIM 配置；不要升级依赖或替换 evaluator。

---

## 2. 执行流程总览：严格自动推进

1. **P16-0：资产与前向一致性核验**。加载 Student/四 Teacher；确认 Student 初始 forward 与历史合并 checkpoint 的 forward 逐元素一致（或完全同一个实例并验 hash）；全部浮点输出有限。
2. **P16-1：不训练的固定机制验证**。按第 3 节执行，生成 `gate_decision.json`，冻结 active_bins。
3. **若门槛 FAIL**：**立即停止**；只写诊断报告和失败原因，不开展 A/B 训练，不做 FID。
4. **若门槛 PASS**：自动进入第 4 节实现预检，预检通过后自动启动 A 与 B 两条完整固定 2K 训练轨迹。
5. 两条都完成后，对各自预先指定的**唯一最终 checkpoint**执行 P50 FID-50K 各一次，严格配对噪声。
6. 汇总结果、原始证据、训练成本和科研判断，打包交接；无论结果如何结束 P16，不新增实验。

中途仅因真实技术错误可修复代码并继续；若更改了会影响已执行实验的训练代码或输入流，应按相同配置从头重做受影响的 A/B 两条轨迹，并记录事故；不得只重跑较差的一条。

---

## 3. P16-1：固定机制验证（决定是否训练）

### 3.1 数据与随机控制

- 使用 CIFAR-10 **test split** 的固定 512 张样本，作为本轮独立机制验证集；仅用于决定是否启用特定 timestep 区间的教师，**不参与 A/B 训练，也不作为最终 FID reference**。
- 从 10K test 样本中按 `torch.Generator().manual_seed(20261118)` 的 `randperm` 取前 512 个索引，保存 512 原始索引和哈希；按该顺序拆成四组，每组 128 张。
- 每组 timestep 从其指定区间内**独立均匀采样**；用独立的固定 generator seed `20261119`，保存每个样本的实际 timestep。
- 每张 clean image 使用 **两个独立噪声重复**，噪声生成器 seed 固定为 `20261120`；合计 1024 个 (x0, t, epsilon) 对。输入归一化和 `q_sample/add_noise` 与 P10 实际训练完全一致，其 `alpha_bar` 按训练时 1000-step linear beta 日程计算。
- 按批运行 FP32 forward，无梯度；同一 noisy input 送到 Student 与对应区间 Teacher；其余 Teacher 不参与该样本。
- 不能在验证时按每个样本的真实 epsilon loss 决定选哪个教师；教师匹配规则只由 timestep 所在区间决定。

### 3.2 必须保存的四组原始指标

对第 b 个 timestep bin，计算：

- `student_epsilon_mse_b`：Student 相对真实噪声 epsilon 的逐像素均方误差均值；
- `expert_epsilon_mse_b`：该区间专属 Teacher 相对真实 epsilon 的均方误差均值；
- `relative_gain_b = (student_mse_b - expert_mse_b) / student_mse_b`；
- `student_expert_disagreement_mse_b`：Student 和 Teacher 预测之间的均方差；
- 512 张图片、1024 个噪声样本的索引与种子，四个 bin 的样本数/实际 t 分布、每 bin 所有指标有限性检查。

注意：epsilon-MSE 不是 FID，专家有优势仅构成蒸馏假设的证据，**不是蒸馏必定提高 FID 的证明**。

### 3.3 唯一、预注册的 PASS / FAIL 门槛与教师掩码

本任务采用**区间级、验证门控**而不是每张图片的“真值挑最佳教师”。

对每个 bin：
`active_b = (relative_gain_b >= 0.01) AND (disagreement_mse_b > 1e-10)`。

整个机制验证 PASS，当且仅当：

1. Student/四专家身份与数值检查全部通过；
2. 上述四 bin 中 **至少两个 `active_b=True`**；
3. 所有 `active_b=True` 的 bin 的 `relative_gain_b` 简单平均 **≥ 0.01**（按固定样本数，此条件与定义相容，明确保留用于审计）；
4. 无缺失证据、非有限数或 Teacher 加载不一致。

将固定 `active_bins`（true 的 bin 编号按升序）连同四组原始结果写入 `runs/gate/gate_decision.json`。**先将它写盘并计算 SHA256，再启动任何训练。**

- **FAIL**：即使只有一个专家表现很好，也不训练；报告“本轮固定门槛未支持足够广泛的专家蒸馏价值”，本轮完成。
- **PASS**：B 只在 `active_bins` 对应的样本上使用专家 KD；对不活跃 timestep 的样本，B 与 A 一样仅使用真实噪声预测 MSE。**不能因后续训练结果任意改变 active_bins。**

该门控为本次具体方法的一部分；将其如实写进方法说明。门控值来自一次预先固定的验证集检查，不叫“搜索最优教师”。

---

## 4. P16-2：合并后蒸馏的两条严格受控训练

### 4.1 两条训练轨迹定义

**A：Post-merge continue-finetuning control（普通继续微调）**

- 初始权重：同一 P11 EMA DeMe `s=0.5` 完整合并模型。
- 训练目标：`L_A = mean_{batch,c,h,w}[(epsilon_student - epsilon)^2]`。
- 只更新 Student，完全不计算蒸馏损失。

**B：Validation-Gated Timestep-Expert-Guided Merge Distillation（P16 方法）**

- 初始权重：同一 P11 EMA DeMe `s=0.5` 完整合并模型。
- 训练目标：

  `L_B = L_noise + lambda_KD * L_expertKD`，固定 `lambda_KD = 0.25`。

- 令样本 i 的原始 timestep 为 `t_i`，所属 bin `b_i=floor(t_i/250)`，`m_i=1` 当且仅当 `b_i` 属于机制验证得到的 `active_bins`，否则为 0。
- 专属 Teacher 的输出为 `epsilon_T,b_i(x_t_i,t_i)`，教师冻结并停止梯度。
- `L_expertKD = mean_{i in batch}[ m_i * mean_{c,h,w} (epsilon_student_i - stopgrad(epsilon_T,b_i,i))^2 ]`。
- **除以总 batch 样本数，而不是 active 样本数**，以免 KD 有效强度随 active 样本占比产生隐式归一化变化。
- B 对没有启用的区间不进行 Teacher 前向；B 不使用 L2-SP、Min-SNR，也不更改原始 Student 模型结构。

本方法必须能够在最终推理时只保留**一个 Student**，不需要运行四专家，不增加推理阶段的网络数量。

### 4.2 与训练一致的张量语义

- `x_0` 从 CIFAR-10 train 获取，保持 P10 的 resize、RGB 与 [-1,1] 归一化。
- `t_i` 从 `[0,1000)` **全局均匀抽样**；这是合并模型对所有 timestep 继续微调，不沿用四个专门专家训练时的 0.4 global/local 混合抽样。
- `epsilon_i ~ N(0,I)`，噪声 `x_t = sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*epsilon`，直接复用 P10 Diffusers DDPM scheduler 的训练 1000-step beta schedule。
- Student 和对应专家输入完全相同 `x_t,t`，输出 epsilon；不要对 Teacher 使用不同 noise seed 或不同 `t`。
- 使用形状为 `[B,3,32,32]` 的 float32 张量；按非 batch 维求 MSE，保留逐样本 mask 后 batch 平均；不要先对整个 batch 做标量平均后再乘权。
- Teacher no_grad、eval、`requires_grad=False`；确认其参数/缓冲区前后完全不变。Student train、梯度非零且有限。
- Student 参数：沿用原完整合并模型的全部 trainable 参数（具体 key 数和数量记录）；不能仅训练 Projection，也不能悄悄切换到无 Projection 模型。

### 4.3 两条轨迹完全相同的固定训练配置

| 项目 | 固定值 |
|---|---|
| Student 初始化 | P11 EMA DeMe s=0.5，SHA256 `49c48057…3d5ad2c2`（以完整 SHA 见上） |
| 正式 optimizer updates | **各 2,000** |
| 训练 seed | `20261118`，A/B 相同 |
| 数据集 | CIFAR-10 train；不包括机制验证的 test 图像 |
| microbatch | **16** |
| gradient accumulation | **4**；名义 effective batch 64 |
| 学习率 | **2e-5** |
| optimizer | AdamW，betas=(0.95,0.999)，eps=1e-8，weight decay=1e-6 |
| LR schedule | cosine，warmup 100 optimizer updates，总 horizon 2000 |
| prediction target | epsilon |
| precision | FP32 |
| timestep distribution | 全局均匀 [0,1000) |
| noise beta schedule | P10 的 1000-step linear DDPM |
| P16 consistency to pretrained base | **无**，A/B 均不额外加入；B 仅新增专家 KD |
| 模型 EMA shadow | **不启用**；固定评价最终 raw Student，A/B 完全相同 |
| checkpoints | 可保存 1000/2000 断点；**仅评价 update=2000** |
| 训练评价 | 禁止中间 FID、禁止挑最优 checkpoint |

**数据配对规定：** A/B 必须采用完全一致的 CIFAR-10 train image 顺序、每个 microbatch 的 timestep 与 epsilon 噪声。以独立、显式的 DataLoader 和 noise/timestep RNG 生成器保证，确保 Teacher 前向不会影响 A/B 的数据 RNG；在训练开始前重置相同初始化/optimizer/scheduler seed。记录输入事件 `(image_indices,timesteps,noise tensor bytes)` 的可复算 rolling SHA256（或等价逐 microbatch 摘要），最终 A/B 的总输入哈希必须完全相同。

**尾部 gradient accumulation：** P10 历史存在 epoch 尾部 microbatch 不足 4 的现象；本轮 A/B 必须使用完全相同的更新边界与处理实现，记录实际 microbatch 数。如果可以通过确定性循环构建保证每 update 正好 4 个 microbatch，以该固定实现用于 **A 和 B**，不必继承历史 P10 的 epoch-tail 行为，因为这是新的对照实验。不得 A/B 使用不同的有效 batch 或最后一步含不同样本数。

### 4.4 共享 V100 的显存与模型加载

- 当前历史 P15 Student 单进程训练约 1.9GiB CUDA allocated；实际 GPU 整卡常有其他任务占用。因此**先检查可用显存**，不可直接将四支完整 Teacher 全部常驻 GPU。
- 推荐策略：Student 在 GPU；四个 Teacher checkpoint 常驻 CPU（或 CPU offload）；每个 microbatch 根据所属 active bin 提取对应子 batch，将**该 bin 的 Teacher 临时移动到 GPU**进行无梯度前向，完成即转回 CPU/释放临时引用。不能让所有 Teacher 同时消耗显存，也不能更改原始模型身份。
- 允许只做工程层面的缓存以提高效率，但不能改变 Teacher 的权重、precision、forward 语义。
- 如果内存不够，可在**正式训练前**一次性采用固定后备方案 `microbatch=8, gradient_accumulation=8`，使名义 batch 仍为 64；必须同时用于 A/B，从头开始，报告变更、原因、可用显存和有效样本数；不允许训练到一半只改 B 的 batch。
- 只能使用已授权 GPU；绝不结束别人的进程、调 CUDA 全局设置或切换 GPU。

### 4.5 最小实现预检（仅 PASS 后执行）

1. 复制历史已运行的 Student forward/checkpoint 加载逻辑；固定同一个 checkpoint 的两份独立 Student 实例，参数张量完全一致；不共享 optimizer state。
2. teacher no_grad、eval，梯度始终为 None，Teacher 训练前后哈希或状态张量一致。
3. B 在 active bin 上的 KD 为非零有限值，在 inactive bin 上 KD 项严格为 0；确认 `lambda=0` 时 B 的梯度与 A 在相同输入上数值一致。
4. 使用固定小 batch，手算一次 KD 的 per-sample mask/reduction；确认未错误除以 active 数量，MSE 未被重复梯度累积平均。
5. A/B 至多各跑 3 个**隔离的预检** optimizer updates，并核对 Student 的主干与 Projection 均可变化；预检 checkpoint 不进入正式训练。
6. 检查 forward 在 `t=0,249,250,499,500,749,750,999` 边界的 expert 路由准确。
7. P50 evaluator 可以严格加载训练结束将保存的单 Student 格式；预检只验证 forward/hash，不跑 FID。
8. 自检 A/B 真实输入事件的固定 seed 逻辑与哈希能匹配。

预检技术不通过，允许修复真实代码错误后重做预检；如无法解决，则停止，不能使用无关模型或放宽机制 gate。

### 4.6 正式训练执行与结果登记

- 先完成 A，再完成 B（或因 GPU 调度调换顺序，但冻结全部输入流与配置）。
- A/B 各自独立完整初始化同一个 Student checkpoint；不得让 B 从 A 的训练成果继续。
- 记录每个 update：step、学习率、训练噪声 MSE、（B）KD loss、active 样本占比、总 loss、有限性、loss 记录的精确定义。
- checkpoint-2000 导出为与 P11/P15 evaluator 兼容的**单模型**，包含权重 SHA256；检查 A/B 均可严格加载且输出有限。
- checkpoint 身份与最终状态必须独立记录；不将中间训练 loss 或专家 epsilon MSE 当作 FID。
- A/B 最终参数不应与初始模型完全相同；Teacher 必须不变。
- 如果明确故障导致某一条轨迹未完成或输入序列不同，修复后重训受影响轨迹；不得替换配置或选择更好 checkpoint。

---

## 5. P16-3：仅两次正式 FID-50K

### 5.1 固定协议

两次都遵守**已有 EMA P50 leading 50-step DDIM**，严格复用 P11/P15 正式 evaluator：

- CIFAR-10 train 50K reference `.npz`，SHA256
  `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`；
- `pytorch-fid==0.3.0`，InceptionV3 pool3/2048D；
- 50,000 张 RGB 32×32 PNG，batch 16，3125 batches；
- 初始 noise seed = `20261024 + batch_index`；
- `eta=0`，使用 EMA P50 的历史 scheduler 配置，不误用 corrected P100、legacy P100 或新 sampler；
- A、B 与历史 P11 DeMe s=0.5 的 3125 batch 初始噪声 hash 逐批精确相同；
- 只使用各自 update=2000 最终 raw Student；禁止任选 EMA/raw 或最佳 checkpoint 导致隐性选择。

如模型保存格式与 evaluator 不兼容，修复**加载格式**，不得改变模型参数、网络架构、scheduler 或样本生成规则。

### 5.2 固定对照和科研解释

| 模型 | 训练情况 | P50 FID |
|---|---|---|
| 原始 EMA DeMe s=0.5 | 历史 P10 四专家 + P11 合并，不再训练 | `5.4089827665` |
| A：普通继续微调 | 新增 2K updates，噪声 MSE | 待测 |
| B：分段专家蒸馏 | 新增 2K updates，噪声 MSE + 专家 KD | 待测 |

**判断规则事先固定：**

- `FID_B < 5.4089827665` 且 `FID_B < FID_A`：当前单 seed / 固定 P50 设定下观察到方法相对两种对照的**正向数值增益**。
- `FID_B < FID_A` 但 `FID_B >= 5.4089827665`：蒸馏优于相同继续训练，但没有击败历史最佳；不可称整体生成性能提升。
- `FID_B < 5.4089827665` 但 `FID_B >= FID_A`：额外训练后得到好结果，但不能将优势归功于蒸馏。
- 其他情形：负结果。

无论数值差多少，完整报告三组 FID 和两两差值；差距很小时用“观察到”而非“显著”。**不因为 B 未胜过 A 就改 λ、不扩大 seed、不补评 P100、不自动 P17。**

### 5.3 样例图像

原始正式 PNG 保留 Linux；可从**预先固定的索引**导出小型 same-seed A/B/原始 DeMe 对比样例，仅用历史已生成的原始 DeMe 图像和本轮 A/B 50K 输出，**不新增采样任务**。若历史原图无法直接访问，在交接中说明不可复用，不额外生成；样例只是审阅材料，不作为 FID 的替代。

---

## 6. 验收、证据与 P14/P15 增量交接

输出根目录：
`deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118/`

### 6.1 精简报告（仅必要、但信息完整）

`验收/00_INDEX_AND_STATUS.md`：任务状态、是否 gate PASS、训练与 FID 是否执行、阅读顺序。  
`验收/01_ASSET_IDENTITY_AND_FORWARD_AUDIT.md`：Student/四 Teacher 来源、完整 SHA256、模型格式、Projection、严格加载与 forward 一致性。  
`验收/02_GATE_DIAGNOSTIC.md`：512 test 数据索引、timestep/noise seed、四组 epsilon MSE、分歧和 active_bins、PASS/FAIL 原始规则及结果。  
`验收/03_METHOD_IMPLEMENTATION.md`：具体计算图与 loss、教师路由、active mask、lambda=0 梯度一致性审计、参考论文与创新边界。  
`验收/04_CONTROLLED_TRAINING.md`：A/B 参数、逐 update、输入哈希配对、2K 更新完成状态、耗时、GPU、checkpoint 与技术故障；若 gate FAIL，写明训练未执行。  
`验收/05_FID50K_RESULT.md`：两项 P50 实测、历史 5.408983、两两差值、noise bank、sampling identity；gate FAIL 则写明未执行。  
`验收/06_FINAL_RESEARCH_DECISION_AND_WORK_HANDOFF.md`：是否真正观察到训练型增益、能说与不能说的科研结论、课程论文如何使用、P14/P15 原资料对应位置。

### 6.2 机器可读与轻量原始证据

`验收/data/` 至少包括：
- `asset_registry.json`：全部 Student/Teacher 原权重路径、SHA256、model key/shape 审计；
- `gate_diagnostic.json`、`gate_decision.json`：全部预注册字段与冻结的 active_bins；
- `training_protocol.json`、`paired_input_audit.json`、`train_summary.json`：A/B 配置、完整输入流配对哈希、最终状态；
- `fid_results.json`、`fid_comparison.csv`：仅实际完成的结果；
- `evidence_registry.json`：记录每条结果原始位置和归档副本路径。

`验收/code/`：本轮实际运行的训练脚本、gate 程序、启动脚本和评价 wrapper 副本及源码 hash。  
`验收/evidence/`：固定机制诊断、公式与路由预检、A/B 命令和 status、轻量日志、noise-bank 对照、最终评价 JSON，以及主要模型的 hash 清单。  
不打包全量权重、训练样本、50K PNG 或 Python 环境。

Linux 原始 runs 路径完整保留。P14 Master Archive 与 P15 Addendum 原件不得修改；P16 只生成增量交接文档。

### 6.3 打包及同步

生成：`deliverables/DEME_POSTMERGE_EXPERT_KD_P16_20261118.zip`，记录 SHA256。  
ZIP 应内含可阅读任务结论和证据，不含大型权重/海量图片。  
若 Windows 挂载可用，可同步用户既定验收盘；若 `stale file handle` 或未挂载，**不修复共享系统**，只报告 Linux 精确路径、ZIP hash 和故障说明，留给用户自行转存。

### 6.4 完成/停止标准

- Gate FAIL：**机制验证完成、明确失败、未训练、未 FID、正确打包**，任务即完成。
- Gate PASS：**A/B 两条各 2K 更新 + 两次固定 P50 FID + 全部证据交接**，任务即完成。
- 明确不可恢复技术故障：记录已完成的证据、缺失步骤和根因判断；停止并如实报告，不擅自扩大资源或更改科学方案。
- 禁止报告“性能提升”而不同时报告原始 DeMe 和 A 同预算继续微调；禁止在无相关先行文献系统排查的情况下报告“首创”。

---

## 7. Luna 完成后仅需最终回复这些信息

1. Student 与四个 P10 EMA 专家原始路径、各 SHA256、严格加载/输出核验是否通过。
2. 四个 timestep bin 的 Student vs Teacher epsilon MSE、relative_gain、disagreement；最终 `active_bins`、门槛 PASS/FAIL、gate JSON hash。
3. Gate FAIL 则明确写“未启动训练与 FID”，直接给归档路径；无需再列下列训练成绩。
4. Gate PASS 则列 A/B 各 2000 updates 的真实状态、GPU/耗时、loss、paired-input SHA256 与最终模型 SHA256。
5. A/B 两项 P50 FID-50K、历史基准 5.4089827665、`B−A`、`B−历史`。
6. 是否同时优于两个对照；如果没有，明确说明**尚未获得更强训练算法**。
7. 评估完整性（每组 50K、同噪声 3125/3125、FID reference 与 sampler 版本）、异常与限制。
8. Linux 验收目录、ZIP 绝对路径、ZIP SHA256、Windows 同步状态。

**最终声明：P16 按预注册门槛与固定预算结束。不自动启动 P17，不提出新实验链条。**
