# DeMe 论文—官方源码—本地实现对照手册

## 1. 代码版本和对照规则

- 论文：[Decouple-Then-Merge: Finetune Diffusion Models as Multi-Task Learning](https://arxiv.org/html/2410.06664v2)，CVPR 2025。
- 官方代码固定版本：[commit 13d74a81b73706ec1dfea8c0ad08f395acba24f3](https://github.com/MqLeet/DeMe/tree/13d74a81b73706ec1dfea8c0ad08f395acba24f3)。
- 项目源快照和补丁： [original/](../../P06_20261020_01/source/original) 与 [patched/](../../P06_20261020_01/source/patched)。固定 source 没有被正式全参数 run 改写。
- Adapter-only 实际训练入口：`DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/runtime/train_unconditional_deme.py`，对应固定 patched trainer 的单次日志 overlay。
- Full-finetuning 实际入口：[`train_unconditional_deme_full.py`](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py)。它是独立的正式 overlay，目标是恢复完整主干更新，保留原 DeMe 方法模块。

论文公式中的 E 表示对训练图片、timestep 和噪声抽样取期望；代码里每次更新用有限 batch 对这个期望作 Monte Carlo 估计。

## 2. 方法一览表

| 论文方法 | 论文表达/位置 | 本地代码位置 | 输入→输出与张量形状 | 本地状态 |
|---|---|---|---|---|
| DDPM 前向加噪 | 方法背景：q(x_t\|x_0) | DDPMScheduler.add_noise，full trainer 921–923 | x0、epsilon 为 B×3×32×32；t 为 B；输出 x_t 同 shape | 1000 train steps，linear beta |
| Noise prediction MSE | Eq. (2) | full trainer 949–961 | U-Net 输出 epsilon_hat；目标 noise；同 shape | epsilon prediction |
| Timestep experts | Method / DeMe framework | branch命令及 run_config | 一个分支的局部 t∈[a,b) | 四支各 250 timesteps |
| Probabilistic Sampling | Method; 概率 p 取全局，否则局部 | full trainer 909–918 | 每微批量一次 mode coin flip，再生成 B 个 timestep | p=.4 global，.6 branch-local |
| Consistency Loss | Eq. (4) | full trainer 933–963; helper 63–68 | 同一个 x_t,t 上 Student 与 Teacher 输出 B×3×32×32 | frozen Teacher；Student 受两项 loss 梯度 |
| Channel-wise Projection | Method / Projection module | patched `unet_2d.py` 223–249,311–359 | 特征 B×C×H×W 经 1×1 C→C | CIFAR-adapted 9 层、491,520 参数 |
| EMA | 实现技巧 / Appendix | full trainer 583–594,1002–1045 | 权重向量逐步平滑 | 每次有效 optimizer update 后更新；保存 EMA checkpoint |
| Task Vector | Eq. (7) 定义任务向量 | patched `task_vectors.py` 29–55 | 同一模型 state_dict 做逐项差分 | 忽略 int64/uint8 buffers；其他 tensor 检形状/dtype |
| Task Vector merge | Eq. (8) | patched `merge.py` 25–61 | 原模型 + 加权差分 | 本地候选系数由本地网格搜；论文网格细节不全 |
| DDIM generation | Implementation Details | evaluator 181–239 | latent→50步 scheduler latent→PIL | 50步、eta=0、RGB32×32 |
| FID | FID-50K protocol | evaluator 124–176 | 真实/生成 Inception pool3特征→高斯分布→FID | pytorch-fid 0.3.0，2048D |

## 3. 每个主要公式与真实实现

### 3.1 前向加噪与 DDPM 训练目标

**逐项输入输出：**clean image/noise/noisy image都是B×3×32×32，t是B维整数向量；add_noise输出与图片shape相同。若某像素实际噪声为−1、U-Net预测−0.6，该像素平方误差是0.16，batch loss是各图像与像素误差的均值。

**数学：**

    q(x_t | x_0) = N(sqrt(alpha_bar_t) x_0, (1-alpha_bar_t) I)
    x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) epsilon,  epsilon~N(0,I)
    L_denoise = E || epsilon - epsilon_theta(x_t,t) ||²

**通俗解释：**先知道原图与噪声，然后按 t 混合成 x_t；训练 U-Net 把混进来的噪声找出来。

**代码：**[full trainer 第 898–923 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L898)产生 noise/timestep 并调用 scheduler；[第 949–961 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L949)比较模型输出和 noise。

**形状：**训练 micro-batch16，图片 B×3×32×32；noise、x_t、epsilon_hat 都相同 shape；t 是 16 维整数向量。

**小例子：**若 x0 某一归一化像素为 0.5、噪声为 −1、该 t 的信号系数为0.8，则 x_t 对该位置是 0.8×0.5 + sqrt(1−0.8²)×(−1)。模型目标是预测出 −1。

### 3.2 四个时间专家与概率采样

论文把训练时间轴切成 N 个相邻不重叠区间；本地 N=4，分支命令明确设置四个区间。

小例子：t=600属于B2 `[500,750)`，所以在B2训练时是local timestep；它在B0里不属于local range，但仍可能由global mode抽到。

训练循环每个 micro-batch 用 `random.random() < kd_global_ratio` 选择 mode：

- Global，概率 .4：从 [0,1000) 采样并追加 999−t 的对称值。
- Local，概率 .6：从 [low,high) 采样并追加 low+high−1−t。

这不是 batch 内每个样本各掷一次 mode 硬币。mode 是微批量级；timestep 向量再按 B 维生成。代码通过 batch 前半的随机 t 加对称补充 t，使 timestep 覆盖更平衡。实际用 batch64 的早期 Adapter-only 运行每次 DataLoader batch 就形成一个完整 update；Full run micro16×4时，每个 micro-batch各有一次门控。

若 local/global 区间内部均匀，分支区间内单个 t 的边际概率为 `.4/1000 + .6/250 = .0028`；区间外为 `.4/1000 = .0004`。因此在该分支自己的 250 timestep 范围内，抽样密度是范围外 timestep 的七倍，但全局路径仍给所有 timestep 留有覆盖。

### 3.3 Teacher、Student 和 Consistency Loss

**输入输出shape：**Student与Teacher各接收B×3×32×32和B维t，返回B×3×32×32噪声预测；二者elementwise MSE归约为scalar loss。

**论文目标：**方法的 Eq. (4) 将当前分支模型输出与原始预训练模型输出拉近，避免每个时间专家离开共同初始化过远。

    L_consistency = E || epsilon_theta_i(x_t,t) - epsilon_theta_0(x_t,t) ||²

**代码：**teacher 被 `requires_grad_(False)`、`eval()`；[teacher_forward_no_grad](../../P06_20261020_01/source/patched/deme_contracts.py#L63)在 `torch.no_grad()` 下执行。Student 前向正常保留图。实际 loss 在 [full trainer 第 933–963 行](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py#L933)：epsilon 模式下 `loss = mse(student,noise)`，`kd_loss = mse(student,teacher)`，然后 `backward(loss+kd_loss)`。

**梯度归属：**Teacher 输出只是常数目标，不会收到 gradient；Student 主干和 projection 的权重都能从总 loss 获得梯度。Adapter-only 模式只有 projection requires_grad=true；Full 模式主干与 projection都更新。

**小例子：**Teacher 预测 0.7，Student 预测 0.9，真实噪声 1.0。去噪目标把 Student 从0.9推向1.0；一致性项又把它向0.7拉。两项是权衡而非互相替代。

**实现边界：**论文强调 consistency training；当前代码里两项直接等权相加，未另有独立 lambda 参数。这是从真实运行代码确认的实现事实。

### 3.4 Channel-wise Projection 与九层结构

**小例子：**C=2时W是2×2矩阵。初始化identity就把通道向量(a,b)原样传过；训练后W可以学出(a+0.1b,−0.1a+0.9b)这样的通道混合。

**论文表达：**对中间特征 F_t 添加通道映射，W∈R^{C×C}，W 初始化为单位映射；在每个层次位置变换 feature 的通道，不改变其 H×W。

**本地实现：**`add_adapters()`根据已加载模型 block/channel 配置构造不带 bias 的 `Conv2d(C,C,kernel_size=1)`。初始化将每个 1×1 kernel 填成 eye(C)。forward 中每个 down/up 非 skip-conv block 后各调用一次，再加 mid 一次。

**CIFAR 层位表：**实际 `block_out_channels=[128,256,256,256]`，形成 Down0=128、Down1/2/3=256、Mid=256、Up0/1/2=256、Up3=128。总数 `2×128²+7×256²=491,520`。固定源码对应 [constructors](../../P06_20261020_01/source/patched/diffusers/models/unet_2d.py#L223) 和 [forward](../../P06_20261020_01/source/patched/diffusers/models/unet_2d.py#L311)。

**为何不是 13 层：**13 是固定训练入口在未使用预训练 config 时的 6-stage 默认 U-Net 的候选插入数量，不能把该形状映射到 Google CIFAR 模型。公开论文 CIFAR 的具体 projection 层清单未知；论文36.80M与本地36.24M仍是差异，不为参数匹配而添加猜测的层。

### 3.5 Adapter-only 与全参数优化器

**小例子：**若玩具U-Net有10个主干参数和2个projection参数，Adapter-only优化器看到2个；Full-finetune优化器看到12个。真实本地模型分别是491,520和36,237,827个可训练参数。

优化器从所有 `model.parameters()`中挑 `requires_grad=True` 参数。Adapter-only 路径在加 projection 前冻结主干；所以输出为约491,520 trainable parameters。Full trainer 只有当 `add_lora_layer`为真且 `full_unet_finetune`为假时才冻结；正式 run 同时开 projection 和 full flag，于是主干未冻结，加上 projection，总 trainable count=36,237,827。全参数记录和梯度证据位于 [正式 full run](../../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028)。

命令行中的 `--add_lora_layer` 是旧 flag 名称。本地添加的不是通常意义上的低秩 LoRA A/B 两矩阵，而是满秩 1×1 通道投影。

### 3.6 梯度累积、更新数和 EMA

**EMA小例子：**若decay=.9、上一步EMA权重1.0、当前权重1.2，则新EMA=.9×1.0+.1×1.2=1.02，比单步值1.2平滑。

Accelerate 的 `gradient_accumulation_steps=4`；每个 micro batch=16。每次前向/反传不是一次 optimizer update。只有 sync gradients 时 optimizer 生效、global_step 加一，才算有效更新。训练循环也会记录每次 update 的 elapsed、denoise loss、consistency loss。

EMA 对参数做时间平均：

    theta_ema(t) = decay(t) × theta_ema(t−1) + (1−decay(t)) × theta(t)

正式配置用 warmup EMA，max decay .9999、inv_gamma1、power.75。Optimizer 更新后才 `ema_model.step()`；Checkpoint 保存时暂时把 EMA 权重拷入 U-Net state_dict，随后恢复在线权重。

### 3.7 Task Vector 与 merge

**Task Vector小例子：**若基础标量权重为2、某支训练后为2.3，Task Vector是+0.3，只记录模型相对共同起点学到的变化。

对每个 key：`tau_i[key] = theta_i[key]−theta0[key]`。四个分支分别从同一个 theta0 初始化，保证差分可比。然后：

    theta_merge[key] = theta0[key] + sum_i weight_i × tau_i[key]

代码会验证 key/shape/dtype；对不参加向量运算的整数/uint8状态保留基础模型值。`TaskVector.apply_to()` strict load 后输出模型。合并函数调用 [merge.py](../../P06_20261020_01/source/patched/merge.py#L25)，正式评估会逐候选调用它。

**对照解释：**
- Equal `[.25,.25,.25,.25]`：系数和1，四支各自贡献相同权重。
- Selected `[0,.25,.25,.25]`：系数和.75，既删除B0，也减小总增量。
- Scale-matched `[.1875]*4`：系数和.75，保留所有分支，整体缩放 Equal 的 delta。

因此 P5 中 scale-matched 低于 Equal 而 B0-off normalized 高于 Equal，不能把旧 Selected 的改善说成“B0有害”。

### 3.8 DDIM、图像转换和 FID

**DDIM更新式：**先估计干净图 `x0_hat=(x_t−sqrt(1−alpha_bar_t)×epsilon_hat)/sqrt(alpha_bar_t)`，再用下一个较小timestep的alpha得到x_prev。eta=0时不额外抽逐步随机噪声。一张32×32 latent被U-Net预测50次，batch输出仍是B×3×32×32。

**FID小例子：**在一维玩具feature中，真实图feature均值0、生成均值1且方差相同时，FID只剩均值差平方1；均值/方差越接近，FID越小。真实FID使用2048维features的均值和协方差，并非单图一一配对分数。

评估器从固定模型 scheduler config 加载 DDIMScheduler，再将 merged U-Net 传给 DDIMPipeline。生成循环每批最多16张，用 `generator.manual_seed(seed+batch_index)`，调用50个推理步并要求 `output_type="pil"`。随后确认 PIL mode RGB、尺寸32×32，并以 PNG 保存。

FID 评估使用固定 CIFAR-10 train 50K 图片生成 reference mu/sigma。InceptionV3 pool3 2048维，real 与 generated 均通过 `pytorch-fid==0.3.0` 路径提取统计量。FID 是两组 feature 高斯分布间 Fréchet 距离。5K 候选只适合筛选，正式对照使用50K。

论文报告原始DDPM FID4.42、DeMe After Merge3.51；但4.42在表中引了Ho等人文献，完整模型revision与评测协议未公开到可证明等价。本地13.363528和论文4.42差异仍无确证根因。不要用调参“逼近”论文数字。

## 4. 论文—代码—本地证据链

| 主张 | 论文证据 | 本地运行证据 | 结论级别 |
|---|---|---|---|
| N=4、p=.4、每支20K、batch64、LR2e-4 | CIFAR Implementation Details | Adapter和Full run Config/command | 已对齐主要训练数值 |
| 全部timestep分四区间 | DeMe Method | branch范围与每支实际`status.txt` | 已实现 |
| Probabilistic Sampling | p全局、否则局部 | 每micro batch一次mode和对称采样代码 | 已实现；sampling门控粒度是微批量 |
| Teacher consistency | Eq.(4) | Teacher frozen/no-grad；Student接收两项梯度 | 已实现 |
| Projection 结构 | W是channel-wise C×C | 本地9层，491,520 params | CIFAR具体层位未知；本地适配 |
| 正式 Full-finetuning | 论文公开 trainer 主干参与优化的实现线索 | Full run trainable 36.24M、四支checkpoint | 已真实运行；与论文参数量36.80M有差 |
| Merge Eq.(8) | 原始权重加权各task vector | 公式误差最大约4.77e-7 | 已实现和验证 |
| FID-50K | 论文使用50K生成评估 | 本地50K、50-step DDIM、固定reference stats | 本地内部可比；与论文reference协议完整可比未知 |

## 5. 什么应作为课程答辩结论

可以说：“我们真实完成了四个 timestep experts 的全 U-Net 微调与 projection，完成了 EMA、Task Vector merge 和 50K FID。当前模型是带 CIFAR-adapted 9层projection的 Full DeMe。固定协议下最好 FID9.151351。”

不能说：“我们完全重现论文的36.80M architecture并得到论文同协议 FID。”公开 CIFAR projection layer list不完整；论文reference stats/preprocess来源也未确认；本地最优值仍是9.151351。
