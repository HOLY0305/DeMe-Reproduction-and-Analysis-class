# DeMe 全流程复现时间线

## 0. 阅读这条时间线时的口径

本记录按服务器中的日期目录、运行状态文件、真实命令、Checkpoint 哈希和结果 JSON 回溯。早期方案文档有些内容只是“计划”，不能当成后来真的执行。特别是 P06 初始报告写明目标 Conda 环境不存在、GPU updates=0；真正跑训练发生在后续环境和 GPU 使用路径可用之后。

“为什么选 DeMe”在最初项目记录中体现为一项实验设计判断：DeMe 有一个可以清楚检验的机制链——按 timestep 划分专家、分别微调、再合并任务向量；它能围绕扩散模型训练和参数合并形成课程 Baseline 与后续问题。现有证据支持这是项目设计方向，不能声称目录里记录了当时每一项个人选择理由。初始公平实验计划见 [P05 公平实验矩阵](../../P06G_FINAL_20261022/evidence/P05/FAIR_EXPERIMENT_MATRIX.md)。

## 1. 2026-10-20：固定论文与源码，准备运行环境

### 1.1 论文和代码锁定

- 论文：Decouple-Then-Merge: Finetune Diffusion Models as Multi-Task Learning，CVPR 2025，使用公开 [arXiv v2 HTML](https://arxiv.org/html/2410.06664v2)。
- 官方代码锁定到 commit `13d74a81b73706ec1dfea8c0ad08f395acba24f3`，对应 [GitHub fixed commit](https://github.com/MqLeet/DeMe/tree/13d74a81b73706ec1dfea8c0ad08f395acba24f3)。
- 原始代码与 patched source 分目录保存。P06 source review 记录先从原始快照应用 P05 patch，再应用 P06 patch；407 个 patched tree 文件重放对齐。原始源码没有直接覆盖。

对“官方代码直接运行”需要分清运行错误和静态适配问题：P06首次未能进入依赖导入和训练，是Conda/设备上下文被阻断，并没有声称运行了官方trainer后发生模型训练错误；同时源码检查发现原trainer的默认参数并非CIFAR正式设置（例如resolution、LR、batch和steps默认值不同），原始Projection list基于另一种六阶段U-Net，不能不经检查直接套到Google CIFAR四阶段U-Net；Diffusers也需从固定vendored版本导入。后续P05补丁把Projection按实际config构造、strict校验TaskVector/checkpoint，并精确记有效optimizer update；正式CIFAR命令显式传论文关键训练设置。这些是经静态检查确认的兼容性/配置问题，不是P06记录过的GPU训练失败。

### 1.2 最早的环境阻断

P06 计划的 Conda 环境最初因代理拒绝连接官方 Conda/PyTorch/PyPI 软件源而未能创建。系统 Python 3.14 也不是所需训练环境。目标环境当时缺失 Python3.9、PyTorch、Diffusers、自定义 DeMe helper 等；因此 P06 报告如实记为 Conda blocked、真实 GPU update 为 0。没有用 CPU 假装成训练验证，也没有声称当时 Smoke 成功。

P06 同时锁定补丁和增加 `--smoke_test` 开关。该开关只跳过训练过程中 teacher/student 预览图片，不跳过训练损失、梯度、optimizer 更新或模型保存。这一步解决的是 Smoke 不必在每个 epoch 先跑采样，不代表完整训练已经通过。见 [P06 gate](../../P06_20261020_01/P06_GATE_DECISION.md) 和 [补丁审查](../../P06_20261020_01/SOURCE_PATCH_REVIEW.md)。

继承的P05兼容性补丁还把“达到20K”的计数定义成真实optimizer updates，而不是DataLoader micro-batches/epochs；处理gradient accumulation下的精确停止与恢复步数；补充Teacher no-grad helper和trainable梯度/首步参数变化检查；TaskVector合并增加键、shape、dtype严格检查。这样后来的Smoke能证实真实可训练参数被更新，训练计数也不把4个micro-batch误报成4次有效更新。

## 2. 2026-10-21 至 10-22：建立真实 GPU 执行通道

早期 Codex 执行上下文没有 `/dev/nvidia*` 设备节点，内部 `nvidia-smi` 失败。与此同时普通 SSH 能识别共享服务器的多张 V100。为避免把“沙盒进程看不到 GPU”误当成“机器没有 GPU”，P06G 交付了一个受 UUID 限定、输出可追查的原生 SSH 执行入口与 GPU Runner 记录；它是受控的执行通道，不是 DeMe 方法，也不是新的实验管理平台。

P06G 原始 Inventory 证明当时可见 8×V100；该 Inventory 只说明设备存在，不证明某张卡当下空闲或已授权。后来用户明确授权 Tesla V100-SXM2-32GB UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`，后续真实训练固定使用该卡。

Runner验证期间还修复了一个入口退出状态边界：内部子进程收到130等退出码时，外层CLI必须原样返回并持久记录，不可把外壳层Ctrl-C错误地当成功；执行入口也明确打印被选GPU UUID。离线mock与安全测试通过，但这些runner测试本身不算DeMe训练实验。

授权 GPU Probe 为 0.68 秒；固定环境和补丁路径恢复后，CPU contracts 12/12 通过。可核对版本包括 Python3.9.25、PyTorch2.0.0+cu118、torchvision0.15.1+cu118、Accelerate0.33.0、Transformers4.44.0、Datasets2.20.0、NumPy1.26.3，以及从 patched tree 导入的 Diffusers0.15.0.dev0。P06 最初失败时环境安装的具体获准来源和终端命令没有完整保留；后续交接报告验证了最终运行版本，不应倒推未记录的安装经过。

## 3. 2026-10-22：短程 Smoke、数据/模型固定和 Adapter-only Baseline

### 3.1 数据与模型

- CIFAR-10 train：使用 UofT CS Hub 固定 revision `0b2714987fa478483af9968de7c934580d0bb9a2`，导出 50,000 张 32×32 RGB 图片，并保存原始来源哈希。早先 Toronto 下载路径过慢，未完成的下载被移除后改用固定 revision；完整证据在 `notes/PROGRESS.md`。
- 模型：`google/ddpm-cifar10-32` snapshot `267b167dc01f0e4e61923ea244e8b988f84deb80`。模型 manifest 保留文件信息与哈希；该模型为 CIFAR-10 32×32 无条件 DDPM。
- 训练和 FID 使用同一固定数据/模型路径，后续评估 reference 从 CIFAR train 50K 建立。

### 3.2 小型真实 GPU Smoke

授权 V100 上先做真实 5-step Smoke：5 次有效 optimizer updates，Student 的 9/9 trainable projection tensors 首次更新变化；Teacher/Student loss 有限；EMA 正常更新；Checkpoint 保存约 145 MB。峰值 CUDA allocated/reserved 分别约 0.65/0.79 GB，墙钟 87 秒。后续另做每支五步的短流程、等权 Task Vector 合并和 16 张 DDIM 预览。这个阶段证明训练和导出链路能走通，不代表生成质量基线。

一次 batch64 容量校准为有效运行的一步；峰值 allocated/reserved 约 3.85/4.34 GiB。它是资源校准，不是模型收敛或 Baseline FID。

### 3.3 Adapter-only 正式四分支

后续执行四个 `[0,250)`、`[250,500)`、`[500,750)`、`[750,1000)` 分支，各 20,000 次有效更新，batch64，LR2e-4，p=.4，EMA；训练命令使用 `--add_lora_layer`，当时的逻辑冻结 U-Net，只更新 491,520 projection 权重。各支从同一预训练模型初始化。

Adapter-only 参数配置为 constant LR、0 warmup，且正式命令没有明确传入训练 seed。评估使用等权合并和 50K DDIM 样本，得到 FID-50K **10.487937**。它是有效的本地 DeMe 变体结果，但后来发现它与论文公开 trainer 指向的完整 U-Net 微调不一致，不能冒称原论文的 Full-finetuning Baseline。

同一固定本地协议下Raw DDPM为13.363528，Adapter-only比它低2.875591 FID。这是“原模型经过四支projection-only DeMe训练、EMA、等权合并后的观测结果”；它不是一个单独机制因果分析，也不能由FID值本身推断projection为何有效。

### 3.4 训练/评估链路中遇到的小问题

- 最初 Smoke runner 指向错误的 dataset manifest 路径，修正路径后继续。
- 一次运行没有设置固定 patched-source `PYTHONPATH`，导致导入路径问题；加上固定路径后成功，未替换成不相容的新 Diffusers。
- 初次合并的一个 CPU 断言只有泛化的 AssertionError；拆分检查后确认 dataset、pipeline 和 identity adapter 构造分别正常，没有证据说明 DeMe merge 公式有错。
- Linux kernel 有低于 Diffusers 推荐版本的 warning，但实际训练完成；没有据此修改系统。

## 4. 2026-10-23 至 10-27：MA-BA 探索

MA-BA 的原问题是：如果每个 timestep 专家从多训练更新中得到的“额外收益”不一样，能否把固定总算力从低边际收益分支移到高边际收益分支？它需要回答“分配是否影响合并质量”，还需要回答更难的“在线 utility 是否能预测合并后质量”。

### 4.1 Held-out local-loss probe

首先在 10,000 张 held-out CIFAR 图像上，用分支 loss 在 8K、10K、12K checkpoint 的变化估边际效用/秒。两组噪声/timestep probe 的排序完全反转，Spearman=-1；合并后平均排序差的区间跨零。因此，当前简单的 local denoising loss 不能作为可靠的预算控制信号。真实表格在 [MA_BA_EXPLORATION.md](../../DEME_REAL_EXPERIMENT_20261022/MA_BA_EXPLORATION.md)。

### 4.2 离线 checkpoint horizon 探索

复用已保存的 8K/10K/12K checkpoint，比较等量 40K branch updates 的均匀时长 `(10,10,10,10)K` 与双向转移 `(12,10,8,10)K`、`(8,10,12,10)K`。各方案等权合并。5K 筛选后，Equal 与 B2 多 2K、B0 少 2K 的 skew 使用 50K 新 seed 确认：Equal FID10.521880，Skew FID10.470781，差 −0.051099。

同噪声 bank 的配对 Bootstrap 给出固定模型条件下差值区间约 [−0.0821,−0.0174]。但训练轨迹只有一条，而且候选经 5K 筛选；这些结果支持“这个特定后验 checkpoint组合的 FID 较低”，不能证明训练时长分配的普遍收益或在线 MA-BA。

三个方案标签上各含40K所选checkpoint updates，但checkpoint来自先前已训练到20K的完整branch轨迹，后验取prefix并未真正省下prefix之后的计算；两个skew的实际active training time相对Equal分别约+13秒和−103秒，也不是精确wall/GPU-time匹配。

### 4.3 合并模型边际 utility 的无训练校准

为比 local epsilon-MSE 更接近最终目标，曾对每个 branch 的 8K、12K checkpoint 与其他 branch 10K anchor 做反事实合并，直接采样估计 FID_8K−FID_12K，再除以该 4K 更新时间。两个独立 latent bank 的 4,096 张样本下，离线历史轨迹排序为 B2>B1>B3>B0；后来另一条轨迹的排序为 B1>B0>B2>B3。后者与前者冲突，说明 utility 排序可能强烈依赖训练轨迹。另测试过不需大量生成的uniform-timestep epsilon-MSE：在两个后验skew对照中，loss点差方向都没有按FID-5K/50K收益排序，差值区间也跨零，因此这个低成本proxy同样没有成为可信控制信号。

在线四臂seed20261031的utility预检只看同一个seed自己的12K checkpoint：以四支10K为Equal anchor，逐一把一个分支替换成8K或12K，共8个counterfactual加anchor；每候选两套latent bank、每bank2048张。Utility定义为(FID_8K−FID_12K)/该branch 8K→12K训练耗时，正值表示更多更新降低FID。两个bank同排序B1>B0>B2>B3，于是延续预算给B1/B0、不给B2/B3；local-loss probe两次排序不一致，按预先规则退回Equal。在线计划记录merge proxy SM-active开销3907.89秒、local probe 740.50秒，merge utility占据信号开销的大部分。

直接生成/评估合并模型成本高。历史校准记录中 9 个候选×两 bank 的采样墙钟约 11,519 秒（3.20 小时），FID 特征计算 183 秒，合并约 20 秒；若为了每次分配决策重复大规模采样，信号可能吞噬训练预算。后来在线试验在“成本测量”中使用 SM-active 秒估算费用，但共享 GPU 的 SM-active 也不是绝对独占机器时间。

### 4.4 在线四臂实验和结论边界

训练 seed `20261031` 的四个 arms 使用等权 DeMe merge、相同初始化、同一 50K sample seed `20261401` 和固定 CIFAR reference。方法分别是：

- Equal：各分支最终 20,100 更新；作为均匀预算基线。
- Fixed-skew：给预设 B2 更多更新，最终 `[18,500,20,100,21,800,20,100]`。
- Local-loss：依 held-out loss 规则分配，最终 `[19,000,18,900,18,900,18,900]`。
- Merge-aware：用合并生成质量有限差分选分支，最终 `[14,500,17,500,12,000,12,000]`；utility 开销计入可用训练预算，因此其训练更新数显著少于 Equal。

| Arm | FID-50K | 相对 Equal | Updates B0–B3 |
|---|---:|---:|---|
| Equal | 10.731214 | — | 20.1K,20.1K,20.1K,20.1K |
| Fixed-skew | 10.748534 | +0.017320 | 18.5K,20.1K,21.8K,20.1K |
| Local-loss | 10.837488 | +0.106274 | 19K,18.9K,18.9K,18.9K |
| Merge-aware | 10.799407 | +0.068193 | 14.5K,17.5K,12K,12K |

Equal 和 fixed-skew 实际 SM-active 时间约 5,656 与 5,660 秒；local-loss 的训练加 signal 约 5,581 秒；所以四臂并非严格相同的 GPU 秒。Merge-aware FID 比 Equal 高约0.068，而且更新量明显少，不能把负结果单独归因于 allocation rule，也不能说这一规则赢得公平计算比较。

对四组已有50K图像做了同index配对Bootstrap 1000次。Merge-aware−Equal的95% percentile区间为[+0.0016,+0.1275]，Local-loss−Equal为[+0.0698,+0.1424]，Fixed-skew−Equal为[−0.0056,+0.0407]。这些区间只包含固定模型的样本抽样变化，不包含训练seed变化；反映的是这一seed下的分数差，不是算法总体效应。

在线训练也遇到过可追查的普通问题：B3从12K恢复时在step12,003因可用CUDA内存不足OOM；随后同一获准GPU有足够空闲显存后从Checkpoint续跑，越过失败点，没有杀其他进程。第一次Equal FID watcher因缺patched Diffusers的PYTHONPATH在merge前失败；修正launcher后重新从已有Checkpoint评估。最终四臂结果来自完成的评估文件，不把失败前的部分样本计为FID。

重要结论不是“所有 MA-BA 都失败”，而是：已测试的 local-loss allocation 不稳定；单个在线 Merge-aware arm 在这一 seed/预算下没有改善 FID，且其 utility 测量开销很大；证据不足以证明全部 merge-aware allocation 无效。实际实现的结论是暂停这一昂贵版本，不再追加多轮试验。

第二个训练 seed `20261032` 的计划后来决定不进行完整独立确认；只观察到 B0 部分运行 5,064 update、最新 Checkpoint 5,000，exit143，后按停止决策结束，没有可纳入 MA-BA FID 比较的完整 arm 结果。因此不能把它算成第二个 MA-BA 训练复现。

### 4.5 事后拆分“少训练更新”与“分配规则”

四臂结果之后又从同一 seed 的 12K/14K checkpoint 做了 Equal-14K 对 Merge-aware-56K 的更新数匹配诊断：两边总 branch updates 都是56K，生成10K张，DDIM50，配对图像索引 bootstrap 200次。Equal14K FID-10K=13.015336，Merge-aware56K=12.953795，差 −0.061541；95%区间[−0.156815,+0.053145]跨零。此比较未计入 merge-aware calibration 成本，也只有10K生成图、单训练seed，且不是50K正式确认。

这项诊断说明原始四臂 Merge-aware 的差距不能直接归因于 allocation，也不能单纯解释为“更新较少一定造成FID变差”：更新数匹配后点估计方向转为Merge-aware稍好，但样本区间含零、signal成本被排除。因而 MA-BA 失败机制仍没有被充分识别。更后续的“用8K→12K效用预测12K→14K真实收益”方案有书面计划，但在本次P5之前没有找到完整运行结果；应标为未完成，不能写成结论。

## 5. 2026-10-28：恢复全参数 DeMe 训练

对照论文公开训练代码后，发现原 Adapter-only run 只训练 projection，主干全部冻结。为建立更忠实的 Full-finetuning，创建单独 overlay `train_unconditional_deme_full.py`；保留固定原始和 patched source，不覆盖 Adapter-only trainer。

Full trainer 保留同一个 channel-wise projection、consistency loss、p=.4 timestep sampling、EMA 和 DeMe merge；仅在 `--full_unet_finetune` 开启时避免冻结主干。训练配置固定 seed=20261028，数据 shuffled DataLoader 有独立显式 generator；分支从同一 model revision 开始。有效 batch64 由 micro-batch16×gradient accumulation4 实现，避免一次容纳 64 张图；FP32、AdamW、LR2e-4、cosine scheduler、500 warmup。

与Adapter-only等权结果相比，Full Equal的FID低0.847028（10.487937→9.640909）；但Full run同时改了可训练参数范围、训练seed记录、梯度累积实现、LR scheduler和warmup。因此这两个结果不能用来声称“只因解冻U-Net就提升0.847 FID”。

一个重要架构差异在这里查清：CIFAR model 实际有 4 个 down、1 个 mid、4 个 up block，patch 有 9 个 projection；原训练器在未载入 CIFAR config 时的默认六阶段 U-Net 会出现 13 个候选位置，那不是 CIFAR 模型层数。本地 CIFAR projection 合计 491,520 参数，full model 36,237,827。公开论文数字 36.80M 未提供足够层位细节，保留为复现差异，不通过增添不明层数去凑参数量。

四分支均成功完成 20K updates，状态文件包含 UTC 起止和各自 Checkpoint SHA。总运行约 9.2047 GPU 小时；每支 CUDA peak allocated 约 1.86 GiB、reserved 约 2.03 GiB。每 1,000 updates 保存 Accelerator state，最后保留 Checkpoint；恢复脚本从最新完整 checkpoint 继续。

全参数 equal merge FID-50K 为 **9.640909**。这是全参数训练结果的基准，首次比 Adapter-only 数字更接近论文 DeMe 方向，但仍远高于论文 3.51。后续5K merge系数搜索以 9.237117 作为 Search-selected 的 50K 结果。

## 6. 2026-11-04：P4 来源收口与 P5 merge 对照

P4 直接复查论文表格、补充材料、官方仓库、本地 scheduler、图片路径和模型 hash，未再训练/生成图。确认 DeMe Table 1 原始 DDPM 4.42 行引用 Ho et al.；但无法确认 4.42 的具体权重、完整采样协议和 FID reference。原始本地 DDPM 13.363528 与论文4.42差距仍 UNKNOWN；同一图像用官方 CIFAR FID stats 重算只变动 +0.003054，固定 latent 采样器数值对照没有发现首步或最终图像差异。

P5 针对旧 search-selected `[0,.25,.25,.25]` 混杂“排除 B0”和“总系数和从1降至0.75”，以同噪声 5K bank 直接比较 Scale-matched、B0/B1/B2/B3 normalized leave-one-out，复用模型与 Checkpoint，无训练。

5K 显示全局缩放0.75优于等权；任何 normalized leave-one-out 都较差。5K 配对 bootstrap 的 composition-by-scale interaction 点差 −0.1793，95% percentile CI [−0.3018,−0.0407]，仅是固定模型/参考统计下的生成采样不确定性区间。

随后在同一 50K bank 复核两个新候选：Scale-matched **9.151351**，B0-off normalized **9.863944**。相同 bank 旧 anchors 是 Equal9.640909、Selected9.237117。Scale-matched 比 Equal 低0.489558，也比 Selected 低0.085766；不支持 B0 特异性删除。50K interaction 只是 −0.137269 点差，未单独 Bootstrap。

当前研究建议收窄到“Task Vector 总强度的独立 seed 校准”，不要把这个单模型、单训练轨迹上的 scale 改善包装成新算法。具体事实和统计边界见 [P5 结果分析](../../DEME_REPRO_CLOSURE_20261104/merge_control_5k/RESULT_ANALYSIS.md)。

## 7. 过程中的源码、工程和科研成果分别是什么

| 成果类别 | 内容 | 科研身份 |
|---|---|---|
| 工程复现 | 固定 source/hash、环境修复、GPU UUID 路径、OOM 恢复、Checkpoint/EMA/merge/FID 流程 | 必须的实验基础，不是算法贡献 |
| Adapter-only | 四支各20K、仅491,520 projection参数更新、FID10.487937 | DeMe 的本地受限变体，不是 full-finetune reproduction |
| MA-BA | loss probe、checkpoint horizon、在线四臂，结果与成本有限 | 一次负向/未确定的探索，不证明方向普遍无效 |
| Full DeMe | 全 U-Net + Projection 四支各20K；Equal9.640909 | 可信本地全参数基线，CIFAR projection 细节有适配差异 |
| Search/Scale merge | coefficient search9.237117，P5 scale0.75为9.151351 | 同一个训练轨迹的后处理合并结果，不等于新训练方法或多 seed 稳健性 |

