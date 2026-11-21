# DeMe-P18：P17 合并后继续训练退化的根因诊断任务书

**执行端：服务器 Luna Max。任务日期：2026-11-19。**  
**实验性质：现有证据审计 + 固定模型的无更新推理诊断。**  
**本轮硬约束：正式训练更新 0；新 FID-50K 0；新算法 0；不得修改 P10–P17 原件；不自动启动 P19。**

> 本轮要定位的是：为什么 P11 EMA DeMe s=0.5 的 FID=5.4089827665，在 P17 额外训练 2,000 updates 后，A（只用 Noise MSE）退化为 8.250585481489、B（Noise MSE + 0.25×四专家 KD）退化为 8.099118476988。**B−A=−0.151467004501 是相对 A 的减损，不是 B 对原始 DeMe 的提升。**
>
> 本轮只有在获得直接排他证据时才能写“原因已确定”；否则必须写“已排除什么、有哪些合理嫌疑、为什么还不能确定因果”。

## 0. 项目资产与不可变身份

项目根目录：`/raid/huanghonglin/workspace/Generative`

- P10 原训练：`deliverables/DEME_BASE_SENSITIVITY_20261108/`，四专家以及原始 Full DeMe 训练配置。
- P11 原始强基线：`deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin`，SHA256 `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`，P50 FID `5.408982766483007`。
- P17：`deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/`。
  - A：`runs/training/A_control/checkpoint-2000/diffusion_pytorch_model.bin`，SHA256 `cfe4d1ee330fc090bf5f8fc655f0afcbb5b8b556e346443ebada51072b7ad2be`，FID `8.250585481489`。
  - B：`runs/training/B_expertKD/checkpoint-2000/diffusion_pytorch_model.bin`，SHA256 `c6446f6ba2b3e2d53bb3ddaf52cecdd6a8da3a9afc358afd91a5abdf3c9a76da`，FID `8.099118476988`。
  - 已验收配对训练输入 hash `423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743`，两组各 2,000 updates / 8,000 microbatches / 128,000 样本调用。
  - 源码：`scripts/train_p17.py`、`scripts/p17_common.py`、`scripts/run_p17_fid50k.py`；验收资料在 `验收/`。
- P10 EMA base SHA256 `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`。
- P10 四专家 final EMA SHA256（B0–B3）依次：
  - `80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5`
  - `ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d`
  - `5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e`
  - `2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5`
- 固定 GPU：`GPU-a413347d-e341-ea31-7b08-2edac0221c5b`（共享 V100；不可动其他进程）。
- 正式 FID reference SHA256：`c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。

**注意本地/归档命名混杂：** 先前 Windows `1118/验收` 混合收录 P16 与 P17 文件。在服务器端必须以 P17 路径及 `P17_PREREGISTRATION.json`、`00_MASTER_INDEX.md`、`data/p17_results.json` 为准。`data/training_protocol.json` 和 `data/fid_results.json` 若出现 `P16` / `NOT_RUN_GATE_FAIL`，它们是 P16 资料，**绝不能冒充 P17 正式训练协议**。

新建独立输出根目录：
`deliverables/DEME_P17_DEGRADATION_DIAG_P18_20261119/`

所有写操作只写该 P18 目录。不得就地写回历史 Checkpoint、日志、配置或结果。只从可信本地 P10/P11/P17 代码和 Checkpoint 加载，不调用未知远程代码或下载新的依赖。

---

## 1. 研究问题与预注册假设

要分别回答：

1. **评价技术错误？** P11 原模型通过 P17 评价装载入口运行时，是否产生与 P11 官方入口相同的 epsilon 输出、scheduler 和固定初始噪声下的生成图片？如果不同，首先定位加载/评价错配。
2. **共同训练机制偏离？** P17 A/B 相比 P10 原专家训练，究竟改变了哪些必要条件？尤其模型 EMA、原 Teacher Consistency、timestep 抽样、gradient clipping、训练起点与 optimizer state。
3. **更新是否破坏去噪行为？** P17 A/B 相对于原 P11，在固定测试样本、固定各噪声区间下的 epsilon MSE、输出差异、误差分布如何变化？
4. **蒸馏项究竟有多强？** B 的 `0.25×L_KD` 相对于 `L_noise` 的**损失尺度和梯度尺度**有多大？仅从 loss 数值推断梯度影响是不允许的。
5. **能否识别单一根因？** 若现有资产无法隔离 EMA、Consistency、timestep 分布等多项变化，写明“不能由已有实验唯一确定因果”，并只提出最小后续受控实验方案（本轮不执行）。

先验嫌疑（**不是结论**）：P17 A/B 都没有 P10 的参数 EMA 与冻结基座 Teacher Consistency；P17 的 timestep 为独立全局均匀抽样，P10 原始四专家则使用 global/local 混合并成对采样；P17 未做梯度裁剪、重新初始化 AdamW，从已经合并的 EMA 模型开始继续训练并评估 raw Student。必须用代码与证据逐项核实，不能简单判定 EMA 是唯一原因。

---

## 2. 阶段 0：只读证据身份审计（必须先完成）

1. 校验 P11、P17 A/B 三个 Checkpoint 的文件 SHA256，严格匹配本任务书；核对模型均为完整单 U-Net，337 state tensors，九个 Projection。校验三模型加载后原始 P11 / A / B 的 state digest、forward finite、预测形状和有效 dtype。记录各模型在 `.eval()` 与 `.train()` 固定前向下是否存在差异（仅前向，不做更新）。
2. 对 P17 的两条 `update_log.jsonl` 分别核对 update=1…2000，无缺号、重复或非有限 loss；核对训练输入事件 8,000 条的 digest 与上面固定 SHA 一致。
3. 核对 P17 A/B `run_config.json` 和 `training_summary.json`，真实 optimizer、LR schedule、训练更新、EMA、consistency、gradient clipping、train/eval、teacher 冻结及最终评估的 `raw Student`。必须区分 **Student raw** 与 **EMA shadow**，不能把“初始化来自 EMA 合并”当作“继续训练也使用了 EMA”。
4. 核对 P17 A/B 的原始 FID JSON：模型 SHA、FID、50,000 PNG 数、P50 DDIM、reference、scheduler 来源、同噪声 bank 3,125/3,125，及历史 P11 对照。数据缺失时写出路径和失败原因，不编造。
5. 将所有身份、文件 SHA、状态写入 `evidence/identity_audit.json`。任一关键权重 SHA 不一致则停止 GPU 诊断，提交 `BLOCKED_IDENTITY`。

## 3. 阶段 1：完整的 P10 / P11 / P17 差异矩阵（必须）

逐个核查实际运行源码与命令，而不只抄 README。至少列出：

| 维度 | P10 原始四专家训练 | P17 合并后继续训练 | 可能影响 | 是否已排除 |
|---|---|---|---|---|
| 初始权重与合并状态 | 四支独立从 VainF EMA base 初始化 | 从 P11 s=0.5 合并单模型初始化 | 优化起点不同 | ? |
| 训练目标 | epsilon MSE + frozen-base Teacher Consistency | A=epsilon MSE；B=epsilon MSE+0.25×P10 分段专家 KD | 训练约束不同 | ? |
| EMA | 开启，使用 EMA 专家合并 | 关闭；末态 raw Student 直接评价 | 平滑机制缺失 | ? |
| timestep 抽样 | 按专家 global/local 混合、对称配对 | 全局 `torch.randint(0,1000)` | 任务分布不同 | ? |
| gradient clipping | P10 裁剪范数 1.0 | P17 没有 | 更新稳定性差异 | ? |
| optimizer state | 由基座开始的专家训练 | 合并后新 AdamW state | 动量重置 | ? |
| LR/schedule | 2e-4 cosine warmup500 | 2e-5 cosine warmup100 | 学习率轨迹不同 | ? |
| 训练终点 | P10 20K/branch（EMA） | P17 2K（raw） | 训练预算不同 | ? |
| 更新参数 | Full U-Net+九层 Projection | 相同参数族，但合并后继续更新 | 参数互扰 | ? |
| 数据与归一化 | P10 CIFAR-10 train 32x32 / [-1,1] | P17 PNG cache + float/255 normalization | 预处理是否等价 | ? |

**注意：** P10 和 P17 不只是 EMA/Consistency 有别，绝不能用该矩阵“证明哪一项是根因”。同时核对 P17 A/B 互相之间除了 Teacher KD 之外，输入、参数初始化、scheduler、optimizer 全部一致。

必须引用真实代码文件与行号或命令参数证据；输出 `01_PROTOCOL_DIFF_MATRIX.md` 和 `evidence/source_line_refs.json`。

## 4. 阶段 2：固定评价路径对齐（优先级高，0 训练）

目标：排查 P17 与 P11 **评价入口本身**造成 FID 差异的可能性。

A. 加载**同一个 P11 s=0.5 原始 checkpoint**，分别经 P11 原始评价 loader 与 P17 新评价 wrapper 的逻辑实例化：
- 在相同固定 `x_t`、固定 timestep（`0,25,125,249,250,499,500,749,750,999`）上，比较 epsilon 输出，记录最大绝对误差、RMSE、是否逐元素相同。
- 比较实际 DDIM scheduler 的所有有效配置、50 个 timestep 列表、预测目标、clip_sample、terminal alpha、eta=0。
- 对 `20261024+batch_index` 的前 **2 个**初始噪声 batch 在两条入口上分别生成，不依赖随机全局状态，逐 PNG 统计 SHA 和像素最大差异。条件一致时应确定性一致；若浮点不同，记录硬件/确定性设置与误差，不预设一定零误差。
- 若历史 P11 同批 PNG 仍存在，额外与历史原始图片核对；若不可用，只比较两个入口，不做假设性“与历史 FID 一致”。

B. 检查 P17 A/B 评价文件是否引用与上述 P11 loader 相同的 scheduler、FID reference 和 noise bank；**不要重新跑 50K FID**。

C. 输出 `02_EVALUATION_PATH_AUDIT.md` 与 `evidence/evaluator_probe.json`，明确 `PASS / MISMATCH / UNVERIFIED`。若发现确凿评价错配，报告到此为止，仅做技术归因和必要的只读复核，**不得私自重跑/覆盖历史 FID**。

## 5. 阶段 3：现有训练轨迹与模型变化（0 训练）

A. 从 P17 原始每步日志汇总 A/B：
- noise MSE、KD MSE、total loss 的 update 1–100、101–500、501–1000、1001–1500、1501–2000 的均值、最大、最小；末尾 100 updates 均值；LR 峰值和余弦收敛。
- `0.25×KD/noise` 的数值比，标注其**不是梯度比**；`B−A` 训练损失也不能直接等价为 FID 效果。
- `gradient_norm` 如历史没记录就标记缺失，禁止从 loss 反推。

B. 对 P11→A 和 P11→B 的 state：
- 全量、主干、Projection L2 和相对 L2；每层/每模块参数 delta norm、最大绝对值、与 P11 权重 cosine；输出排序前 20 变化最大模块。
- 在相同 `x_t,t` 上比较 P11 vs A、P11 vs B、A vs B 的 epsilon RMSE/余弦、每 bin 输出差异。
- 检查模型状态是否包含意外 buffer 改变，是否存在 NaN/Inf，所有 337 tensor key/shape 一致。

C. 输出 `03_TRAINING_AND_PARAMETER_AUDIT.md`、`data/update_window_summary.csv`、`data/module_delta.csv`、`evidence/weight_delta_audit.json`。

## 6. 阶段 4：固定 held-out 去噪行为诊断（只推理、不训练）

使用 CIFAR-10 **test**，不与 train 混淆。不使用训练集作无偏诊断。固定 `image_count=1024`，固定排序的前 1024 个 test 样本（若 manifest 顺序不可追溯则用已验证稳定顺序及 hash），每图在每个 bin 抽一个 timestep，总共 4×1024=4096 对 `(x0,t,epsilon)`；固定本包预注册 CPU 生成器 seed `2026111901`，各模型共用完全相同的输入事件哈希。每 bin t 在对应半开区间均匀抽样，epsilon 为 `torch.randn` 固定种子。**此阶段不允许训练、不调整任何模型。**

需要读取模型：P11 s=0.5、P17 A、P17 B。顺序逐模型加载到授权 GPU，尽量避免同时驻留三模型；所有前向 `eval/no_grad`，batch≤16。必要时用 CPU 流式聚合避免占用显存。

对每个模型、每 bin 报告：
- `mean epsilon MSE`、`median per-sample epsilon MSE`、p90、样本数；
- 同输入下相对 P11 的 MSE 差值与百分比、A/B 差值；
- 全局按四个等权 bin 聚合的 MSE（**不要当成 FID**）；
- 如果标准误差可以由每张图四项观测聚合估计，报 paired bootstrap 95% CI（重采样以图像为簇，预注册 1,000 次 bootstrap、seed `2026111902`，只对诊断 MSE，不作训练 seed 显著性主张）；
- P11/A/B 的 epsilon 预测 RMS、偏差均值和差异 RMS；
- 对固定 16 张图像可保存按相同初始噪声生成的 50-step 样例对照网格，**标注为定性诊断**，严禁挑选最好看的索引。

注：P11 在 FID 中使用 50-step DDIM，held-out 单步 MSE 和完整生成 FID 不等价。如果 MSE 与 FID 排序相反，必须明确报告此事实而非修改度量。

输出 `04_HELDOUT_EPSILON_DIAGNOSTIC.md`、`data/heldout_bin_mse.csv`、`evidence/heldout_probe.json` 和（若生成）固定索引图片。

## 7. 阶段 5：无更新的梯度尺度与方向审计（如资源允许）

从 P17 冻结输入事件流选择 microbatch `k ∈ {0,1,2,3,100,101,102,103}`，恢复其**完全一致的**图像索引、timestep 和 epsilon，固定学生 checkpoint **P11 初始权重**；必要时额外在 A/B 末态重复 4 个 microbatch，但不改变参数。

对同一模型与同一 microbatch 分别求 `∇θ L_noise`、`∇θ (0.25 L_KD)`，用 `torch.autograd.grad` 或独立 backward + zero_grad，不调用任何 optimizer.step；Teacher frozen、eval、no_grad，尽可能采用逐 microbatch 计算以限制显存。

记录：
- `L_noise`、`L_KD`、`0.25L_KD/L_noise`；
- noise gradient L2、加权 KD gradient L2、两者 norm ratio、余弦相似度；
- 主干/Projection 分组的 gradient norm ratio；
- 如果 grad 计算 OOM，则只完成单 batch 或跳过本阶段，在输出中明确标注 `RESOURCE_SKIPPED`，**禁止改 P17 训练配置或牺牲共享 GPU 安全**。

这一阶段只能判断 KD 的局部梯度方向与大小，不能证明最终 FID 变化由它引起。

输出 `05_GRADIENT_MECHANISM_AUDIT.md` 和 `data/gradient_probe.csv`。

## 8. 可选、只读参数插值诊断（不做新 FID）

在 P11 与 A/B 的参数之间，分别以 `alpha ∈ {0,0.25,0.5,1}` 构造临时内存中的线性插值模型：`θ(alpha)=θ_P11+alpha(θ_final−θ_P11)`；不要保存为新正式模型、不得做 FID 搜索或从中挑选“优化 Checkpoint”。仅对阶段 4 同一 held-out 输入计算单步 epsilon MSE；若额外 GPU 成本较高，**可跳过**。

该测试只探索“更新幅度与 MSE 的关联”，不能直接证明“FID 退化来自更新过量”，更不能把插值作为新的算法成果。

## 9. 判因规则与最终科学结论

分别给出以下状态：

- `TECHNICAL_MISMATCH_CONFIRMED`：相同 P11 原始模型在两套评价入口下出现明确不一致，并已定位到可重复的实现差异。只可判定存在评价问题，不能未经完整再评价断言 FID 异常完全由此导致。
- `DENOISING_REGRESSION_OBSERVED`：原 P11 与 A/B 在 held-out 相同 `x_t,t,epsilon` 下出现可重复的去噪误差变化；说明去噪行为变了，但不自动证明为何 FID 变差。
- `COMMON_TRAINING_DIFFERENCES_IDENTIFIED`：P17 A/B 共同偏离 P10 的 EMA/Consistency/timestep/gradient clip 等机制；**这是混杂因素，不是因果确认**。
- `KD_GRADIENT_EFFECT_QUANTIFIED`：获得真实梯度比例/方向数据，可解释 B 相对 A 的局部变化，不声称跨训练 seed 显著性。
- `CAUSAL_ROOT_CAUSE_UNRESOLVED`：若无单因素受控消融，不得把某一设置定为唯一根因；必须如实承认。

若希望今后真正确认“EMA / consistency / timestep采样”等哪个因素导致 FID 退化，说明需要哪一种最小单因素训练对照与**同协议正式 FID**，但本轮**只输出建议，不实施**，需要用户之后显式决定。

最终结果须回答：
1. 这次有没有发现评价器或模型装载的技术错误？
2. P17 A/B 共同退化首先有哪些确证的配置差异？
3. 参数和 held-out 去噪表现发生了什么变化，是否与 FID 一致？
4. KD 对 B 的梯度到底有多大、方向如何？
5. 现在能否识别唯一的原因？若不能，最小可证伪对照是什么？
6. 对最终课程报告，如何准确写这段失败实验与局限？

## 10. 交付清单与目录

仅新建：`deliverables/DEME_P17_DEGRADATION_DIAG_P18_20261119/`。

建议结构：

```text
验收/
  00_MASTER_INDEX_AND_STATUS.md
  01_PROTOCOL_DIFF_MATRIX.md
  02_EVALUATION_PATH_AUDIT.md
  03_TRAINING_AND_PARAMETER_AUDIT.md
  04_HELDOUT_EPSILON_DIAGNOSTIC.md
  05_GRADIENT_MECHANISM_AUDIT.md
  06_ROOT_CAUSE_DECISION_AND_LIMITATIONS.md
  07_P14_TO_P17_HANDOFF_ADDENDUM.md
  data/
    asset_hash_registry.json
    update_window_summary.csv
    module_delta.csv
    heldout_bin_mse.csv
    gradient_probe.csv
    evidence_registry.json
  evidence/
    identity_audit.json
    source_line_refs.json
    evaluator_probe.json
    weight_delta_audit.json
    heldout_probe.json
    fixed_noise_probe.json
    logs/             # 审计代码/命令/小文件；不复制大权重和50K PNG
  code/               # 本轮只读诊断脚本及其 SHA256
```

若某阶段不可实施，保留对应文件并写 `NOT_RUN` 与具体原因，不能伪造完成。

可打包精简 ZIP：`DEME_P18_ROOT_CAUSE_AUDIT_20261119.zip`，附 SHA256 sidecar；ZIP 排除大型 checkpoint、全部生成 PNG、50K 原始样本。**不得改 P14/P15/P16/P17 的任何内容。** 只在可信已挂载的 Windows 路径正常可写时同步；若 `/mnt` 仍 stale，记录 Linux 位置，不修复系统挂载。

## 11. 执行安全与停止条件

- **本轮 0 optimizer updates；0 正式 FID；禁止新算法、调参、搜索、拟合、Checkpoint 选择。**
- 不使用当前任务结果回溯更改 P17、P16 等先前预注册条件或失败结论。
- 授权 GPU 仅 UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。共享 GPU 空闲显存不足时依次串行加载、等待或跳过非关键探针，绝不动其他进程。
- 不要求“大量训练直到找出根因”；若证据只能支持嫌疑级结论，如实停止并提交。
- 核对通过即直接执行只读阶段 0–5、整理证据、生成 ZIP，**不需要每阶段向用户请示**。
- 完成或遇到不可安全修复的阻断即停止，**不自动执行 P19**。

## 12. Luna 最终回复模板

按以下顺序汇报，简明但带证据链接：

1. 身份/评价入口：`PASS/MISMATCH/UNVERIFIED`。
2. P10 与 P17 训练协议实质差异列表（附代码证据）。
3. A/B 训练曲线关键统计，P11→A/B 权重位移摘要。
4. 固定 held-out 四 bin epsilon MSE 主表（P11/A/B）与 paired CI。
5. KD 实际加权梯度比、方向（如做成）。
6. **最可能原因、已排除因素、未识别的因果因素**，严格分开。
7. 如有必要，只给一项最小后续验证建议，**不要启动训练**。
8. P18 验收目录、ZIP 路径及 SHA256。

最终一行：`P18 诊断已按规定完成；本轮没有新增训练或正式 FID，研究任务停止。`
