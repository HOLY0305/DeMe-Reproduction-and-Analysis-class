# DeMe 完整实验结果与科研结论

## 1. 全部结果先看身份，再看 FID

本表的“同协议”指采用本地固定模型/采样器/reference实现，不代表与论文完全相同。各实验条件不同的地方在备注列展开。

| 实验 | 训练输入/seed | Updates | 可训练参数 | Merge / 生成协议 | FID | 可支持结论 |
|---|---|---:|---|---|---:|---|
| Raw Google DDPM | revision `267b167d…`；无训练seed | 0 | 未训练 | 固定本地 50-step DDIM、50K、CIFAR train ref、sample seed20261024 | 13.363528 | 本地预训练生成起点；与论文4.42非严格同协议，差距根因未知 |
| Adapter-only Equal | 同一raw模型；正式命令未记录训练seed | 4×20K | 491,520 projection；U-Net冻结 | Equal `[.25,.25,.25,.25]`；50K、DDIM50、seed20261024 | 10.487937 | 比本地raw低2.875591；是结果观测，不解释projection改善机制；不代表full fine-tuning |
| Adapter-only horizon Equal | 同旧branch轨迹取8/10/12K prefix；无独立训练seed | 名义40K选定Checkpoint；真实训练轨迹继续至20K | projection-only | Equal merge；5K选筛，50K独立sample seed20261026 | 10.521880 | 该轨迹的等长checkpoint组合结果 |
| Adapter-only horizon Skew | 同上 | 名义`(8,10,12,10)K`=40K选定checkpoint；并非实际只花40K | projection-only | Equal merge；50K seed20261026 | 10.470781 | 单训练轨迹、后验checkpoint组合略低于Equal；不是online allocation收益 |
| MA-BA Equal | training seed20261031；共同12K prefix | B0–B3各20.1K，总80.4K | Adapter-only | Equal merge；50K seed20261401 | 10.731214 | 四臂探索对照 |
| MA-BA Fixed-skew | 同 seed/init | `(18.5,20.1,21.8,20.1)K` | Adapter-only | Equal merge；同50K bank | 10.748534 | 比Equal +0.0173；无明显收益证据 |
| MA-BA Local-loss | 同 seed/init | `(19,18.9,18.9,18.9)K` | Adapter-only | Equal merge；同50K bank | 10.837488 | 比Equal +0.1063；loss排序规则在probe间不稳定 |
| MA-BA Merge-aware | 同 seed/init | `(14.5,17.5,12,12)K`，总56K | Adapter-only | Equal merge；同50K bank；signal开销计入预算 | 10.799407 | 此次在线实现比Equal高0.0682，且update较少；不能区分算法与较少更新的影响 |
| MA-BA matched-update diagnostic | 同seed20261031的12K/14K checkpoint | Equal `[14K]*4` 对 Merge-aware `[14.5,17.5,12,12]K`，都56K | Adapter-only | 10K、DDIM50、配对sample bank | Equal13.015336；MA56K12.953795 | 候选−Equal为−0.061541，95% CI[−0.156815,+0.053145]；跨零，且未计signal成本 |
| Full DeMe Equal | training seed20261028；各支同一base | 4×20K，总80K | 36,237,827；U-Net+9 projections | `[.25,.25,.25,.25]`；50K、DDIM50、sample seed20261024 | 9.640909 | 当前可信全参数DeMe Baseline，明确标注CIFAR projection适配 |
| Full Search-selected | 同上四支checkpoint | 与Full Equal相同 | 同上 | `[0,.25,.25,.25]`；5K搜索后50K确认 | 9.237117 | 此模型+候选下的search-selected结果；与scale混杂 |
| P5 Scale-matched | 完全复用Full DeMe四支checkpoint | 不训练 | 不变 | `[.1875]*4`，5K seed20261023筛选，50K seed20261024确认 | **9.151351** | 固定模型下整体Task Vector缩放有效的结果；无独立训练seed |
| P5 B0-off normalized | 同上 | 不训练 | 不变 | `[0,1/3,1/3,1/3]`；同50K bank | 9.863944 | 等总系数和下移除B0变差；不支持B0特异性删除 |

原始 JSON 和 Checkpoint 位置在本表各项目目录中；目录导航见 [00_ARTIFACT_INDEX.md](00_ARTIFACT_INDEX.md)。

## 2. 正式 Full DeMe 配置和完成证据

- 模型：`google/ddpm-cifar10-32@267b167dc01f0e4e61923ea244e8b988f84deb80`。
- 数据：CIFAR-10 train 50K，固定 UofT CS revision `0b2714987fa478483af9968de7c934580d0bb9a2`。
- timestep branches：B0 `[0,250)`、B1 `[250,500)`、B2 `[500,750)`、B3 `[750,1000)`。
- 每支 20,000 个有效optimizer updates，seed20261028；同一seed重置 DataLoader generator，各支从同一基础checkpoint独立初始化。
- effective batch64 = micro16×accumulation4，FP32，AdamW，LR2e-4，cosine/500 warmup，p=.4，epsilon prediction，EMA；checkpoint每1000次保存，保留2个rolling状态。
- 每支真实完成 UTC 起止及 Checkpoint SHA 见 [run_config和各支status](../../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028)。四个最终 Checkpoint SHA 分别以 B0 `51b53ba4…`、B1 `0aedc86b…`、B2 `409962a7…`、B3 `8d6ddbaa…` 开头。
- 实测总训练约9.2047 GPU小时；单支CUDA peak allocated约1.86GiB，reserved约2.03GiB。评估与merge时间不计入这个训练用时。

Cosine与500 warmup是该正式本地run的实际配置，论文详细描述并未同样明确写出此scheduler；汇报时把这项差异保留在配置表。

Adapter-only Equal为10.487937，Full Equal为9.640909，相差0.847028；Search-selected Full为9.237117，相对Adapter-only低1.250821。但训练参数范围、seed、scheduler和warmup不一致，这些差异不能作为仅解冻主干的因果效应。

合并系数搜索由本地评估入口先做17个coarse候选、再记录38个fine候选，共55条5K结果；5K样本seed20261023，最终选中系数用sample seed20261024生成50K。论文说明候选用5K样本并最终报50K FID，但没有公开可复现的CIFAR候选网格，所以55候选是本地搜索设计，不宣称与论文搜索逐点相同。

## 3. P5：把系数总量和分支构成拆开

### 3.1 5K同噪声对照

5K结果由同一个初始 latent bank生成，seed20261023、DDIM50，FID reference SHA为`c19ce14b…fe6043`；200次成对非参数 bootstrap只反映固定模型和reference统计下样本抽样波动。

| 候选 | 权重 | 系数和 | FID-5K | 相对Equal |
|---|---|---:|---:|---:|
| Equal | `[.25,.25,.25,.25]` | 1.00 | 14.291227 | — |
| Selected | `[0,.25,.25,.25]` | .75 | 13.785256 | −.505971 |
| Scale-matched | `[.1875,.1875,.1875,.1875]` | .75 | 13.728812 | −.562415 |
| B0-off normalized | `[0,1/3,1/3,1/3]` | 1.00 | 14.526963 | +.235736 |
| B1-off normalized | `[1/3,0,1/3,1/3]` | 1.00 | 14.516696 | +.225469 |
| B2-off normalized | `[1/3,1/3,0,1/3]` | 1.00 | 14.417259 | +.126032 |
| B3-off normalized | `[1/3,1/3,1/3,0]` | 1.00 | 14.560347 | +.269120 |

固定生成条件下：Scale-matched−Equal = −0.5624，95% percentile CI[−0.7401,−0.3624]；Selected−Equal = −0.5060，CI[−0.6927,−0.3170]；Selected−Scale-matched = +0.0564，CI[−0.0442,+0.1548]。这说明整体缩小权重足以解释旧 Selected 的表观提升。

B0-off normalized−Equal = +0.2357，CI[+0.1118,+0.3667]；B0、B1、B2、B3四个leave-one-out候选之间的相对差异区间都跨零。因此5K信号不支持“B0 特异性有害”，而是支持总Task Vector强度更关键。这里的区间不包含训练seed、FID reference采样误差或系数搜索选择偏差。

5K的composition-by-scale交互差分之差点估计−0.1793，95% percentile CI[−0.3018,−0.0407]。这是“缩放效应会随分支构成变化”的初步提示，但不是跨训练seed结论。

### 3.2 50K固定模型确认

P5新增候选与已有Full Equal和Selected 50K结果同用sample seed20261024；50000样本的sample IDs与3125 batch markers hash相同，证明共用同一噪声bank。

| 候选 | 权重 | FID-50K | 对Equal差值 |
|---|---|---:|---:|
| Equal | `[.25,.25,.25,.25]` | 9.640909 | — |
| Selected | `[0,.25,.25,.25]` | 9.237117 | −.403793 |
| Scale-matched | `[.1875,.1875,.1875,.1875]` | **9.151351** | **−.489558** |
| B0-off normalized | `[0,1/3,1/3,1/3]` | 9.863944 | +.223034 |

50K下scale-matched比旧Selected低0.085766，比Equal低0.489558；B0-off normalized反而比Equal高0.223034。50K composition-by-scale DID点差−0.137269，未另外做50K bootstrap，故只视为同方向点估计。

### 3.3 当前结论

**已证实：**在这一个Full DeMe checkpoint和本地固定FID协议下，把四个task vectors均匀缩至原幅度的0.75，生成FID低于等权系数和1的模型；normalized删除任意一个分支都没有比Equal更好，B0删除也不是例外。

**不能推出：**该scale跨训练seed稳定；0.75是普适最优；论文系数搜索与本地相同；该调节构成新算法；B0在不同数据集必需；FID的图像bootstrap等价于训练随机性。

## 4. MA-BA的科学解释

### 4.1 它最初想证明什么

问题A：分支训练更新数不同，是否会改变合并模型生成质量？离线horizon测试显示单一轨迹、单个skew候选下50K FID低0.0511；但更新数标签是从已训练到20K的checkpoint回看选prefix，真实计算量不是严格40K。

问题B：是否能在线估算每增加若干branch更新对merged-model FID的边际效用，并在等GPU预算下超越Equal？这要求utility在新训练seed上有效、计入采样成本，并需跟Equal做匹配预算对照。

这两个问题不同。A一次有小的探索观察，不能替B作证。

已有utility证据是混合的：

| Probe | 测什么 | 结果 | 能说明什么 |
|---|---|---|---|
| Held-out local-loss seed2026102300 | 10K CIFAR test图上比较EMA 8K/10K/12K的 denoising+teacher loss improvement per second | 排序B0>B1>B3>B2；最高减最低差2.853e−9/sec，95% CI[−4.799e−9,+1.051e−8] | 该probe区间跨零 |
| Held-out local-loss seed2026102400 | 同图/Checkpoint，独立noise/timestep抽样 | 排序完全反转B2>B3>B1>B0，Spearman −1；B2−B0=10.958e−9/sec，95% CI[+3.111e−9,+18.805e−9] | 单probe看似有差，但方向与上一probe相反 |
| 两次local-loss平均 | 同一test图平均两次抽样 | B2−B0=4.052e−9/sec，SE2.885e−9，95% CI[−1.603e−9,+9.708e−9] | 仍跨零；不是独立图像集或训练seed重复 |
| Merged global epsilon-MSE proxy | 10K held-out test图、uniform-over-timestep denoising loss，对三个已有horizon merge比较 | Equal loss=.0287384279；B0+2K/B2−2K loss低1.97e−7但FID-5K高+.0831；B2+2K/B0−2K loss高1.494e−6但FID-5K低−.0813、FID-50K低−.0511 | 低成本loss排序没有对应生成FID排序；差值区间都跨零 |
| 旧轨迹merged-FID finite difference | 8K与12K分支替换进其他分支10K Equal anchor；每候选两latent banks | 两bank均为B2>B1>B3>B0；B2的FID改善约+.197～+.198/4K interval，B0/B3额外更新反而变差 | 比local loss更贴近merged generator，但仍是单训练轨迹和小生成bank |
| 在线seed20261031 merged-FID finite difference | 同法、但用该seed自己的Checkpoint和两bank | 两bank均为B1>B0>B2>B3；shares给B1/B0、不追加B2/B3 | 一个seed内部排序稳定，但和旧轨迹排序不同 |

所以“utility能否排序”需要分层回答：branch-local loss在noise/timestep抽样之间不稳定；低成本global epsilon-MSE的点排序也没有按FID改善排序；直接在merge模型生成上测的有限差分在每条轨迹的两个bank内稳定，但跨轨迹排序反向，且采样成本高。没有证据证明它能跨训练seed提前预测收益。

### 4.2 四臂在线结果是什么

Training seed20261031的四臂FID来自同一50K样本seed，但实际更新数和SM-active成本并非严格配平：Merge-aware结束于56K branch updates，Equal80.4K；Equal约5656秒、fixed-skew5660秒、local-loss训练+信号约5581秒。Merge-aware FID10.799407，高于Equal10.731214约0.068193。

Local-loss held-out probe的最高/最低branch排序曾在两次noise/timestep抽样间反向；Merge-aware生成 utility在一个seed的两个bank能给出稳定排序，但仍然没在最终四臂结果中击败Equal。可用性结论是“现有在线信号与预算机制未证明值得继续”，不是“所有allocation算法都无效”。

第二seed只记录一段B0 partial run，没有第二seed完整比较。当前暂停这版MA-BA的理由是可见负结果、训练量少/预算未匹配、utility高采样成本、没有可靠跨seed验证；不是GPU时间长就判科研无意义。

### 4.3 四臂50K成对 Bootstrap 和更新数匹配诊断

四臂50K PNG 后来保存了2048D Inception特征，并对所有arm使用同一图像索引重采样1000次。相对Equal的采样条件区间为：

| 对比 | FID差（候选−Equal） | paired bootstrap 95% percentile区间 | 解释 |
|---|---:|---:|---|
| Fixed-skew | +0.017320 | [−0.005630,+0.040679] | 与Equal的固定模型样本差可由采样波动覆盖 |
| Local-loss | +0.106274 | [+0.069813,+0.142374] | 在这条固定训练轨迹和固定reference下高于Equal |
| Merge-aware | +0.068193 | [+0.001587,+0.127454] | 在这条固定轨迹/预算方案下高于Equal |

Bootstrap条件于四个已训练模型和固定CIFAR reference stats，不重采训练seed，也不包括训练随机性。因此区间不能解释为allocation方法跨训练seed显著更差。原始50K四臂预算也不完全一致：Equal约5656秒、Fixed-skew约5660秒、Local-loss训练加signal约5581秒；Merge-aware proxy预检约3907.89 SM-active秒，local-loss probe约740.50秒。采样校准成本是utility实用性需要面对的主要瓶颈。

另有 Equal-14K 与 Merge-aware-56K 的更新数匹配10K诊断：两者各56K branch updates，FID为13.015336与12.953795，差−0.061541，paired 95%区间[−0.156815,+0.053145]。点估计转向Merge-aware较好但区间跨零；该比较不包括utility测量成本，并非50K确认。它是关键的混杂诊断：四臂原始FID劣势同时伴随更少updates，现有结果不足以量化劣势中有多少来自更新减少、有多少来自分配规则。

## 5. 论文数值对照与复现限制

| 结果 | DeMe论文报告 | 本地 | 能否直接比较 |
|---|---:|---:|---|
| 原始 CIFAR DDPM | 4.42 | 13.363528 | 否。论文4.42表格行引用Ho et al.，实际checkpoint和row-specific完整协议未知；本地fixed DDIM比较未发现实现错误，但根因未知 |
| DeMe After Merge | 3.51 | Full Equal9.640909；Full search9.237117；P5 scale9.151351 | 只能视为各自来源内的结果。论文CIFAR projection逐层配置、FID reference preprocessing、最终weights未完全公开可复核 |
| Full model parameters | 论文36.80M | 36,237,827（36.24M） | 已确认存在约562,173参数差；不能靠补层猜测解释 |

来源溯源补充：DeMe论文Table 1把原始DDPM `Before-finetuning` 的4.42标注为引用Ho et al. (2020)；Ho论文和Google CIFAR模型卡公开报告的相关FID是3.17。DeMe正文另外描述CIFAR使用50-step DDIM，但没有逐项证明4.42一定由当前Google revision、相同50-step sampler和相同FID reference重新评估得到。3.51是DeMe作者报告的After Merge结果，公开细节能确认四支训练和5K候选/50K最终评价的总体流程，却不能逐项还原CIFAR reference preprocessing、特定权重hash和完整系数候选表。来源：[DeMe论文](https://arxiv.org/html/2410.06664v2)、[Ho et al.](https://arxiv.org/abs/2006.11239)、[Google CIFAR DDPM model card](https://huggingface.co/google/ddpm-cifar10-32)。

raw FID诊断已确认固定模型hash、采样器更新数值、输出RGB/PIL路径和reference替换影响极小；未确认FP32对比官方FP16的50K质量影响。已有日志不支持把13.36归因于MA-BA或adapter-only，因为raw模型根本没参加DeMe训练。

更细的原始核查：固定Google snapshot的`.bin`和`.safetensors`含328个张量且逐张量一致；相同初始noise下本地与官方Diffusers DDIM路径的首步U-Net输出、首步scheduler更新、最终uint8图像hash一致。固定生成图改用DeMe仓库发布的CIFAR stats，FID仅从13.363528变到13.366581（+0.003054）。本地正式raw评估是FP32，官方DeMe入口使用FP16；单图对照最大像素差1、平均约0.171，但没有50K精度A/B FID，因此精度能否解释大差异仍UNKNOWN。完整证据见 [P3 DDPM诊断](../../DEME_REPRO_ALIGNMENT_20261028/01_DDPM_FID_DIAGNOSIS.md)。

本地身份应写作：**Full-finetuning DeMe with CIFAR-adapted 9-projection implementation，固定本地FID协议**。这是可信、可复核的本地Baseline，不是逐细节和数值无差异的论文复现。

## 6. 可复用研究能力与后续研究缺口

### 已建立的能力

- 固定上游commit、模型revision、CIFAR源和检查点hash。
- CIFAR完整UNet/Projection训练、Teacher no-grad、梯度检查、有效更新计数、EMA及断点恢复。
- 四分支从同源初始化，task-vector strict key/shape/dtype 检查，合并公式逐项误差校验。
- 固定noise bank，50-step DDIM、5K筛选和50K评估。
- 用paired sample bootstrap分析固定模型条件下的生成抽样不确定性，并避免把它叫训练seed置信区间。
- 记录计算测量费用而不仅看更新数量。

### 课程作业要补什么

1. 若课程评分要求完整方法改进，应基于当前Full baseline做一个小而明确的消融，例如global scale是否需要在验证bank校准、固定0.75与Equal比较；保持独立最终FID bank。
2. 至少对关键改进做独立训练seed，保证相同训练步数/训练时间与相同评估条件。
3. 说明论文协议未知与本地projection适配，报告结果身份，不能用adapter-only与full run做单因素因果结论。

### 投稿层面还缺什么

- 多训练seed下scale收益和方差。
- 预先锁定候选scale，避免对同一个训练模型反复搜索造成选择偏差。
- 验证signal是否跨seed、跨模型或数据设置迁移，是否有比简单固定系数更好的预算/质量收益。
- 清楚的近邻文献方法级区分与公开脚本/配置/结果。
- 若声称相对DeMe本体方法有新颖性，需解释它回答的是不同问题；简单平均Task Vector缩放已是已有merge系数搜索空间中的操作，不足以单独构成贡献。

目前最稳健的科研决定：保留DeMe全参数模型作研究基础；暂停昂贵的MA-BA allocation实现；允许将global Task Vector scale当作一个待独立seed检验的观察，不先宣称创新方法。
