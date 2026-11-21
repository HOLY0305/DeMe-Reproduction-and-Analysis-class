# DeMe-P17：合并后四时间步专家蒸馏的严格 A/B 训练验证——服务器端 Luna Max 完整执行任务书

> **版本：** 2026-11-18 / P17-v1（冻结实验协议）  
> **执行者：** Linux 服务器端 Luna Max  
> **项目根目录：** `/raid/huanghonglin/workspace/Generative`  
> **新目录：** `deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/`  
> **唯一授权 GPU：** `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`（Tesla V100-SXM2-32GB，遵守共享 GPU 规则）。

## 0. 执行授权与最终目标

**立即执行，过程中不需要再向用户申请普通步骤的逐项许可**。本轮是 P17 **独立的、预注册的后续实验**，不得把 P16 `Gate FAIL` 改成 `PASS`，不得删改 P16 原报告。P16 的 Gate 检查的是四专家是否在至少两个 timestep 区间平均 MSE 领先 1%；它**不是**蒸馏训练有效性的必要条件。本轮明确取消 Gate 阻断，直接做**一次、仅一次**固定的严格 A/B 训练验证。

核心问题：在固定的 EMA DeMe s=0.5 合并模型上，在相同 2K 继续训练预算下，加入按 timestep 路由的四支冻结 DeMe 专家预测蒸馏，能否使最终 **FID-50K** 同时优于不加 KD 的继续微调（A）和未经继续训练的历史合并模型？

**本轮固定训练方法（不得临时调参/挑教师）：**
- A：原合并 Student + 真实噪声预测 MSE，2,000 optimizer updates。
- B：同一个原合并 Student + 完全相同真实噪声预测 MSE + `0.25 × 四专家分段输出 KD`，2,000 optimizer updates。
- 四个 timestep bin 都作为 Teacher 路由目标；**不是**使用 P16 的 `active_bins=[3]` 去只蒸馏 B3。本轮把 P16 结果作为解释性背景，**不参与教师选择**，避免事后选择性构造优势。
- A/B 必须使用相同的 CIFAR-10 train 样本顺序、timestep、Gaussian noise、optimizer、学习率、batch、训练更新数及初始 Student；唯一区别为 B 的教师输出蒸馏项。
- 评价：A/B 各一次正式 **P50 leading DDIM FID-50K**，仅评估 update=2000 的**最终 raw Student**。历史未继续训练的 EMA DeMe s=0.5 使用已有 FID `5.4089827665`，无需重评。
- 总正式预算 **4,000 optimizer updates + 2 次 FID-50K**；不根据中间数值修改训练设置。

**科研身份：** DeMe 本身已有 Teacher consistency；模型合并后蒸馏也有相关研究。本项目的候选贡献是“针对 DeMe 的固定 timestep 专家路由、在合并后单模型上实施输出蒸馏并做训练预算控制”，**不宣称首次给 DeMe 加 KD，不宣称学术领域首创或已经实现改进**。只有正式数据支持才可描述本配置下的正向观察。

---

## 1. 必须准确复用的资产和身份

所有相对路径均相对于项目根目录。先检查路径确实存在并 SHA256 与下列完全一致；若不同，优先查 P11/P16 真实登记，不得“找个差不多的”替代，不能未经解释直接继续。

### 1.1 初始化 Student 与历史基线

| 资产 | 真实路径 / 固定身份 |
|---|---|
| VainF EMA 原基座 | `deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/` |
| 原基座 U-Net SHA256 | `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9` |
| **唯一 Student 初始化** | `deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin` |
| **Student 文件 SHA256** | `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2` |
| 合并来源 | P10 EMA Full DeMe 四专家、向量权重 `[0.125,0.125,0.125,0.125]` |
| Student 结构 | 含 9 个 Projection 的完整已合并 U-Net；P16 核实 337 个 state tensors |
| **正式历史 P50 FID-50K** | **`5.4089827665`** |
| 历史 P100 corrected FID | `4.4886572043`，只作背景，本轮严禁新增 P100 |

P11 的 `.bin` 是已经序列化的完整 U-Net 模型对象，**不要**把它误当成普通 `state_dict` 加载到无 Projection 的 U-Net；不要再次插入 Projection。参考 P15 的已验证加载器：`deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/scripts/run_p15_minsnr5_p50.py` 的 `torch.load` 完整模型加载路径。具体文件格式应由实际 Python 检查确认。训练前从该唯一文件分别创建 A、B 的独立 Student 实例，并比较初始 `state_dict` digest 以及固定输入的 epsilon 前向输出完全一致；无共享 optimizer state。

### 1.2 四个冻结 Teacher——只用原 P10 EMA Full DeMe

使用 `deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/branch_XX/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin`，其中 `XX=00,01,02,03`。这是 P16 已通过 strict loading 与身份核查的四支 **20,000 updates** 原始 EMA 专家，不允许使用 P13 的 L2-SP 专家或 P15 的 Min-SNR 专家。

| Bin | Timestep | Teacher 文件 SHA256 |
|---|---|---|
| B0 | `[0,250)` | `80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5` |
| B1 | `[250,500)` | `ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d` |
| B2 | `[500,750)` | `5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e` |
| B3 | `[750,1000)` | `2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5` |

按照 **P16 已经成功的构造/严格加载路径**：从原 EMA base 构造带 9 个 Projection 的 U-Net，调用与原训练相同的 `add_adapters()` 或等价方法；对每支 EMA `state_dict` 执行 `load_state_dict(strict=True)`，验证 337 个 tensor key/shape/dtype、prediction type=epsilon；全部 Teacher `eval()`、`requires_grad=False`，前向用 `torch.no_grad()` / `torch.inference_mode()`；检查前后权重未变。P16 通过的负载/前向核验无需重跑 512×2 个样本，但本轮仍需做最小身份与边界 smoke test。

P16 历史 Gate JSON SHA256 `ec51608f41416a91629b133977f3f7977fdc01651783c4c7ea0730b69b86193c`、结果 `active_bins=[3]`。**仅记录为历史证据，不读取这个 active list 来决定本轮 B 的 loss 或中止训练。** 如果 P16 资料在服务器存在，优先拷贝一份引用，不得修改原文件。

### 1.3 历史训练器、采样器和环境

- P10 原 Full DeMe trainer：`deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py`，或 P10 原任务实际记录的版本；数据归一化、UNet forward、1000-step linear DDPM beta 日程以实际训练成功的代码为准。
- P11 P50 正式 sampler：`deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_sampling.py`；P15 P50 wrapper 可用作完整 U-Net 加载与 sampler 配置参考。
- 环境以历史 P15 真实命令为准：如 `/raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/python`、patched `PYTHONPATH`；先验证存在，不擅自升级依赖。
- 服务器上所有原 P10–P16 的 checkpoint、代码、FID 结果和归档均只读；新文件只能写到 P17 目录。

---

## 2. 先冻结唯一实验配置，再运行

**使用 ZIP 内 `P17_PREREGISTRATION.json` 作不可变配置。** 将其复制进 P17 `runs/protocol/`，记录 SHA256，正式训练之后不得修改；如果仅修复实际加载/日志代码 bug，另写补丁版本和 diff，不能更改实验语义。

### 2.1 两条训练轨迹（只有 KD 不同）

| 参数 | A：标准继续微调 | B：四专家路由 KD |
|---|---|---|
| Student 初始化 | P11 s=0.5 同一 SHA | 完全相同 |
| 正式 optimizer steps | **2,000** | **2,000** |
| 数据 | CIFAR-10 **train** | 完全相同 image indices |
| batch | microbatch=16，gradient accumulation=4，effective=64 | 相同 |
| 训练 seed | `20261118` | 相同 |
| timestep | 每样本全局均匀 `t∈{0,…,999}` | 相同 |
| 输入噪声 | 独立标准高斯 `epsilon∼N(0,I)` | 相同 |
| 训练目标 | epsilon MSE | epsilon MSE + 0.25×Teacher KD |
| AdamW | `betas=(0.95,0.999), eps=1e-8, weight_decay=1e-6` | 相同 |
| LR | `2e-5` | 相同 |
| scheduler | cosine，warmup 100 optimizer steps，total 2000 | 相同 |
| 精度 | FP32 | FP32 |
| Student 可训练参数 | 完整原 U-Net + 9 Projection，全参数 | 相同 |
| 模型 EMA shadow | **禁用**（评价最终 raw Student） | 相同 |
| 原 P10 Teacher consistency | **不增加** | **不增加**；只新增以下 KD |
| gradient clip | 不额外新增；如不可避免保留原共用实现则 A/B 完全一致并写明 | 相同 |
| 模型选择 | **只评价 update=2000 最终模型** | 相同 |
| 训练完成后推理 | 只需单一 Student | 只需单一 Student，Teacher 不参与 |

**总样本调用量**：`2,000 updates × 4 microbatches/update × 16 samples/microbatch = 128,000`，每条轨迹相同；不将“2,000 updates”误写成 epoch。若 GPU 显存不足，只允许在正式训练前统一选择 `microbatch=8，accumulation=8`（effective batch 仍=64），A/B 均从零开始且记录变更；不允许只修改 B，也不允许训练途中悄悄改。

### 2.2 KD 数学定义（无 Gate，四区间全启用）

对第 `i` 张 CIFAR-10 train 图，令 `t_i` 是它的训练扩散时间步，`b_i=min(3, floor(t_i/250))`。从原 P10 选择冻结专家 `E_{b_i}`：

`x_ti = sqrt(alpha_bar[t_i])*x0_i + sqrt(1-alpha_bar[t_i])*epsilon_i`

`eps_S,i = Student(x_ti, t_i).sample`

`eps_T,i = stopgrad(Teacher[b_i](x_ti, t_i).sample)`

`L_noise = mean_i[mean_(c,h,w)((eps_S,i - epsilon_i)^2)]`

`L_KD = mean_i[mean_(c,h,w)((eps_S,i - eps_T,i)^2)]`

- **A：** `L_A = L_noise`。
- **B：** `L_B = L_noise + 0.25 * L_KD`。

**非常重要：** Teacher 路由只依赖 `t_i`，不依赖真实 epsilon 的逐样本损失、不读取 P16 Gate、不按性能选择专家、不附加 Min-SNR 或 L2-SP。**B0–B3 四个区间都使用各自的 Teacher**。Student/Teacher 的输入 `x_t, t` 必须逐元素一致，Teacher 输出只作 frozen target；KD 先对非 batch 维求均值，再对整个 batch 求均值。A 与 B 的 noise loss 数学定义完全一致。不得因为 B0 原专家略差就跳过它，否则本轮不再是固定全教师实验。

### 2.3 具体微批次的正确实现示意（**伪代码，需嵌入历史真实训练框架**）

```python
# images: CIFAR-10 train, normalized like P10; indices/timestep/epsilon precomputed
x_t = noise_scheduler.add_noise(images, eps, timesteps)
student_eps = extract_epsilon(student(x_t, timesteps))  # [B,3,32,32]
noise_per_sample = (student_eps - eps).square().flatten(1).mean(1)
loss_noise = noise_per_sample.mean()

if variant == "B":
    teacher_eps = torch.empty_like(student_eps)
    with torch.no_grad():
        for b in range(4):
            mask = (timesteps >= 250*b) & (timesteps < 250*(b+1))
            if mask.any():
                # 实际实现须考虑 CPU->GPU 的模型位置和激活显存
                teacher_eps[mask] = extract_epsilon(teachers[b](x_t[mask], timesteps[mask]))
    loss_kd = (student_eps - teacher_eps).square().flatten(1).mean(1).mean()
    loss_total = loss_noise + 0.25 * loss_kd
else:
    loss_kd = torch.zeros((), device=student_eps.device)
    loss_total = loss_noise

# 每四个 microbatch 执行一次 optimizer.step。使用 Accelerator 时必须
# 核对内部梯度累积处理，不要再重复除以 4；若手动累积则每 microbatch
# backward(loss_total / 4)。两个分支必须完全相同。
```

须在最终报告写明 `.sample` 还是普通张量、每个模型实际预测形状；不能从中间 feature 蒸馏而仍声称 epsilon-output KD。

---

## 3. A/B 输入流必须逐元素配对——不能只写“seed 相同”

为避免 DataLoader、教师前向、CUDA RNG 或崩溃恢复引入混杂变量，请采用**独立于模型计算的预生成/可复算输入流**：

1. 数据集固定 `CIFAR10(train=True)`；使用 P10 已验证 deterministic transform（如 32×32 RGB 转 Tensor，归一化到 [-1,1]）；不在两组间使用独立随机数据增强。
2. 创建一个可复现的长度 128,000 的 `image_index_stream`。推荐 `torch.Generator(device="cpu").manual_seed(20261121)`，反复生成 CIFAR-10 train 的完整 `randperm(50000)`，拼接截取前 128,000 个索引。冻结为紧凑 manifest（可以存数组和 SHA；不要存全图副本）。
3. 对每个**逻辑 microbatch 序号** `k`（0–7999），使用独立 CPU `torch.Generator`，固定 timestep seed `20261122 + k`，采样 16 个整数 `[0,1000)`；另一个独立 CPU Generator seed `20261123 + k`，采样对应 `(16,3,32,32)` 标准高斯。将训练图、timesteps、noise 一起送入 GPU；A/B 以相同 k 取得同样输入。CPU 生成高斯后 `.to(device)`，避免模型前向改变输入 RNG。
4. 在 `optimizer.step` 之前按顺序为每个 microbatch 保存轻量 `input_event_sha256(k)`，哈希至少包括**实际 image indices、timesteps、noise float32 原始 bytes**（如存在任何 stochastic transform，也必须哈希最终 `x0` tensor）。对整个训练更新流计算 `stream_sha256`；A/B 的 8,000 个事件的哈希必须全部精确一致，不能只检查开头、结尾或 aggregate loss。
5. **模型初始化/优化器的随机数生成器**与输入流生成器分离；Teacher 前向不得修改上述输入事件。A/B 可独立顺序运行，不必同时占用 GPU。
6. 记录每次 optimizer step 的 microbatch 数=4；若采用 8×8 后备，则事件数量=16,000，双方一致，并另行冻结事件流与配置。不得把历史 P10 的 epoch-tail accumulation 不足当作本轮必须继承的行为。
7. 恢复训练时必须恢复 optimizer/scheduler/Student、global step、RNG 状态以及下一个输入事件索引；证据不足以保证严格续跑时，**不要从看起来差不多的点续跑**，而应在固定配置下从零恢复受影响分支，并记录技术原因。不得只为了提升性能重跑。

**A/B 输入哈希相同是硬性验收条件**。不相同则不能声称是严格受控对照，更不能将 `FID_A−FID_B` 归因于 KD；先排查纯工程错误。训练顺序与 GPU 占用不作为正向结果依据。

---

## 4. 执行阶段与通过条件

### Stage 0：身份检查与环境预检（训练前）

- 精确核对 Student SHA、四个 Teacher SHA、P10 训练和 P11/P15 P50 evaluator 代码 hash、CUDA 授权 UUID、GPU 实际空闲显存、CIFAR-10 train、50K reference 文件存在。
- Student 含 9 Projection，四个 Teacher 按 P16 构造器 strict=True 成功加载；所有模型 `epsilon` 输出有限、形状 `[batch,3,32,32]`。
- Student A/B 初始化 digest、固定输入前向完全一致；Teacher `no_grad`、`eval`，前后状态 hash 一致。
- Student 全参数可训练，Teacher 全冻结；保存 param counts、训练/评价架构身份、环境版本。
- 如身份、权重、GPU 授权或数据无法核实：停止，不训练，也不尝试用类似权重替代。

### Stage 1：训练代码与损失的最小 smoke test

- 先完成完整的 deterministic input stream manifest，并验证 A/B 重放时各事件 hash 相同。
- 边界测试 timestep `[0,249,250,499,500,749,750,999]` 必须分别正确路由到 `[0,0,1,1,2,2,3,3]`。
- 固定一个小 batch，人工核验 `L_noise` 与 `L_KD` 的逐样本 reduction 及权重 0.25；KD 有限、非负、通常非零。
- 用同一 Student/input，在 B 代码路径临时设 λ=0，仅用于验证**noise-only 前向和梯度等价于 A**（恢复固定 λ=0.25 后才能正式训练）；如存在 dropout，要固定模型状态与 RNG，容差必须记实。
- A/B 分别在隔离副本中测试不超过 3 个逻辑 optimizer updates（不纳入正式训练的 2K）；确认 Student backbone 和 Projection 都有梯度、能更新，Teacher 无梯度且状态不变；确认 Student 单模型能被 P50 evaluator 严格加载。
- 若一次性把四 Teacher 全放 GPU 可能导致 OOM，允许固定 CPU-offload/按 bin 临时加载等**保持数值语义**的工程优化。正式开始前用与 B 相同的**最坏情况每个 microbatch 四个 bin 都出现**测试 GPU 容量。不得终止其他共享 GPU 进程。
- 若 16×4 不足，可在两条正式训练都未开始前冻结共同的 8×8 后备；记录技术原因；两条都改。若 A 已开始而 B 发现 16×4 不可运行，只能在同配置完整重跑 A/B 或停止，不能在不公平的两套配置间比较。

**Stage 1 PASS 不代表算法有效，只代表代码可安全执行；与 P16 的专家 MSE Gate 毫无关系。**

### Stage 2：正式 A/B 两条各 2K updates

- 顺序建议先 A 再 B（只在确实的服务器调度需要下调换，方法保持固定）。
- 两个分支分别从同一个原始 P11 Student checkpoint 初始化，reset optimizer、scheduler；从固定 input-event k=0 开始。
- 使用冻结的 `P17_PREREGISTRATION.json`，记录命令、代码 hash、开始/结束时间、GPU UUID、运行内存、每 update LR / noise MSE / KD MSE / loss / elapsed_seconds。
- A 不运行 Teacher 计算；B 只在 forward 时使用冻结 Teacher；**A/B 训练样本/噪声配对无偏差**。
- 允许保存断点供意外恢复，但**只允许 update=2000 的最终 raw Student 进入正式评价**；不使用 checkpoint=1000 或其他 step 选择最优模型。
- 每条必须 2000 条有效 optimizer update 状态；无 NaN/Inf/OOM 未处理错误，input hash 全匹配，最终 checkpoint SHA 及模型前向可核实。
- 保留初始 Student、A/B 最终模型的参数差异范数（只作诊断，不是 FID）。

### Stage 3：仅 A、B 两次正式 P50 FID-50K

**参考基准与固定协议：**
- 历史 EMA DeMe s=0.5：`5.4089827665`（P50 leading）；不重算。
- 生成：50,000 张 RGB 32×32 PNG；batch=16，3,125 batches；每批初始噪声 seed=`20261024 + batch_index`；`eta=0`。
- 使用 P11/P15 历史 EMA leading **50-step DDIM** schedule / scheduler，与 P15 P50 完全相同；**不得**切换到 P100 corrected、P100 legacy 或 Google non-EMA 的 scheduler。
- FID reference：CIFAR-10 train 50K reference `.npz`，SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。
- 计算：`pytorch-fid==0.3.0`，InceptionV3 pool3 2048D；50K 生成样本按原脚本计数和 FID。
- A/B 和历史 P11 EMA DeMe s=0.5 的初始 noise hashes 逐批验证 **3125/3125 exact match**；记录 model/sampler/scheduler/reference/full evaluator SHA 与最终结果 JSON。
- 只允许使用预先指定 `checkpoint-2000` 的 **raw Student**；推理时不需要 Teacher；不要把 B 的四专家 ensemble 输出代替单模型采样。
- 若单纯工程故障中断生成，依历史 P15 的进度记录、固定 seed 和 batch 完成 marker 恢复，最终核对唯一 50K 图片、3125 hashes 和原样本协议；不得仅因 FID 不佳重跑生成。
- 一次 FID 只能在完成完整 50K 后计算；不做 5K 评价选择、不找 seed、不改 `eta`、不调 sampler。

**唯一判断表：**

| 关系 | 客观结论 |
|---|---|
| `FID_B < FID_A` 且 `FID_B < 5.4089827665` | 在**此单训练 seed + 此 P50 协议**下，观察到新增蒸馏训练相对于两种对照的正向数值增益；不得称统计显著或普适 |
| `FID_B < FID_A` 且 `FID_B >= 5.4089827665` | KD 胜过等预算普通继续训练，但没有超越历史最佳 |
| `FID_B >= FID_A` 且 `FID_B < 5.4089827665` | 新训练使模型优于历史基线，但 KD 本身没有优于等预算对照，不得称新训练算法贡献 |
| `FID_B >= FID_A` 且 `FID_B >= 5.4089827665` | 本固定训练型方法没有显示改善 |

此外必须记录：`B−A`、`B−historical`、`A−historical` 的**精确有符号差值**；如 B 最好但只差 0.01–0.05，不宣称稳定、显著或普遍增益；正式科研论文需要更多随机种子/置信评估，**本轮禁止因此自动扩增预算**。

### Stage 4：科研解释和证据交付

报告须明确：P16 Gate FAIL 是曾有的**前置机制筛选失败**，P17 是一个**预先新登记的、不依赖 Gate 的独立训练验证**，不能将 P16 结果篡改为 PASS。P17 的全专家 KD 不保证教师在每个 bin 更优，B0 已测得略差，这正是方法潜在风险之一。结果正负均保留。

---

## 5. 全部强制记录与可复核验收

新目录：`deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/`。先 `mkdir -p`，在其中创建：

```
DEME_POSTMERGE_KD_AB_P17_20261118/
  protocol/P17_PREREGISTRATION.json     # 冻结原版；保存哈希
  scripts/                             # 新开发但实际运行的代码/启动脚本
  runs/
    preflight/                         # 身份、路由、梯度、显存和输入流预检
    training/A_control/
    training/B_expertKD/
    evaluation/A_P50/
    evaluation/B_P50/
  验收/
    00_MASTER_INDEX.md
    01_P16_VS_P17_PROTOCOL.md
    02_ASSET_IDENTITY_AND_PRECHECK.md
    03_P17_METHOD_IMPLEMENTATION.md
    04_PAIRED_TRAINING_A_B.md
    05_FID50K_RESULTS.md
    06_RESEARCH_CONCLUSION_AND_HANDOFF.md
    data/
      p17_results.json
      p17_results.csv
      asset_registry.json
      preflight_audit.json
      input_stream_manifest.json
      paired_input_audit.json
      training_summary_A.json
      training_summary_B.json
      fid_protocol_registry.json
      evaluation_noise_bank_pairing.json
      evidence_registry.json
    code/                               # 本轮真实执行脚本副本 + SHA
    evidence/                           # 轻量训练/评估 JSON, log, status, cmd, hash
```

### 5.1 必须提供的证据

1. **资产**：Student + 四专家路径与完整 SHA256、Student/Teacher 337 tensors 结构核对与 strict load、模型/构造器源码 SHA、基座 identity、Trainer 环境。
2. **P16/P17 关系**：P16 Gate FAIL 的原始历史结论、为何 P17 决定直接训练、明确没有改写旧 Gate/旧文档。
3. **代码**：完整新训练脚本、P11/P15 evaluator wrapper、loss 实现位置、输入事件生成代码、运行命令、代码 SHA、最小实现 diff。
4. **预检**：边界路由、Teacher 冻结、A/B λ=0 梯度一致性、Student 主干与 Projection 梯度、GPU 可用显存与 B worst-case forward、安全可复算输入事件。
5. **训练**：A/B 各 `2000` 条有效 update；准确真实训练设置/耗时；终模 checkpoint SHA、模型结构 digest、实际峰值显存、seed 和 optimizer/scheduler，逐 update log。
6. **配对**：**A/B 全部 input event SHA 完全一致**，报告事件数量、完整事件序列的哈希、任何异常/重跑原因；只说 same seed 不足。
7. **FID**：每条 50K PNG、3125 noise hashes、reference SHA、P50 sampler/配置 SHA、原始 FID JSON、模型/checkpoint hash、耗时；历史 5.4089827665 对照。
8. **结论**：逐项公平比较 B vs A vs 历史基线，禁止只报 `B < 5.408` 而忽略 A。没有正面提升也要完整交付。
9. **技术事故**：是否中断/恢复、checkpoint 选择、模型序列化/加载问题与修复；不允许抹除失败日志。

### 5.2 压缩交付

- 归档 `验收/` 与小型配置/代码/日志；**不要打包大型 checkpoint、50K PNG、CIFAR 全数据或虚拟环境**，只保存其精确 Linux 路径和 SHA256。
- 新建 `deliverables/DEME_POSTMERGE_KD_AB_P17_20261118.zip`、`.zip.sha256`，给出绝对路径和 SHA256。
- P14 Master Archive、P15 Addendum、P16 Gate 验收原件全部保持不变；P17 的 `06_RESEARCH_CONCLUSION_AND_HANDOFF.md` 应明确如何与这三套档案合并用于 Work。
- Windows 挂载如 `stale file handle`、目标不存在：不修复共享系统；记录 Linux 归档路径和状态，交由用户自行转移。
- **全部步骤完成后立刻停止**；不自动搜索 lambda、不探索仅 B3 教师、不追加 5K/50K 评价、不重训新 seed、不启动 P18。

---

## 6. 禁止事项与故障处置

**严格禁止：**
- 修改 P16 Gate 阈值、篡改 P16 gate 文件或将 FAIL 改写为 PASS。
- 在本轮只蒸馏表现较好的 B3、丢弃 B0–B2；或根据 P16 样本损失动态选 Teacher；这会把事后观察变成未记录的模型选择。
- 更换初始化 checkpoint / 改到 EMA Raw、P10 Equal 或 P15 Min-SNR 的训练模型。
- B 从 A 结果继续训练；两条改变更新数、输入流、optimizer/LR、训练批大小或推理 sampler。
- 新增训练期间的 FID、在多个 checkpoint 之间选最好者、调整 λ、训练超过 2K、增加 seed 或新增其他方法。
- 把训练 loss、Teacher MSE 或 5K FID 冒充正式 50K FID。
- 把普通继续微调获得的提升归功于专家 KD。
- 声称“首次在 DeMe 上使用知识蒸馏”或“领域首创”。
- 停止其他人的 GPU 进程、切换 GPU、改共享服务器配置、修改 P10–P16 历史归档。

**技术故障处理：** 允许有明确原因且不改变科学语义的源码修复、断点恢复（有完整 RNG/input stream 证明）或受影响轨迹重启。若故障无法修复，交付部分证据并停止；**绝不能因 FID 不如预期而重训、更改系数或增加实验**。

---

## 7. Luna 最终回复格式（必须逐项给实数）

1. `Stage 0/1 PASS/FAIL`，若 FAIL，原因及未执行项目。
2. Student 与四 Teacher 的精确路径和 SHA256、加载/模型前向/Prediction type 结果。
3. P16 Gate `active_bins=[3]` 是历史诊断，本轮 B 为**四专家全区间蒸馏**，确认 P16 原件未改动。
4. A、B 各 2,000 updates 的状态、真实 microbatch/accumulation、耗时、最终 model SHA256 和训练输入流 SHA256（应完全一致）。
5. B 的 KD loss 路由、梯度和 Teacher 无更新的证据。
6. 原始 `FID_base=5.4089827665`、`FID_A`、`FID_B`；计算 `FID_B−FID_A`、`FID_B−FID_base`、`FID_A−FID_base`。
7. FID-50K 完整性：50K 张/模型，3125 batch hash 精确匹配，reference/scheduler/evaluator SHA 和 GPU UUID。
8. 是否同时优于两个对照；是否仅为单 seed 数值观察；不能报告超出证据的学术结论。
9. 异常、恢复、复测、缺失证据；P14/P15/P16 增量交接说明。
10. Linux 验收目录、ZIP 绝对路径、ZIP SHA256、Windows 同步状态。

最终一行：**“P17 已按固定 A/B 方案完成或按明确技术错误停止；没有根据结果调参，也没有自动开启后续实验。”**
