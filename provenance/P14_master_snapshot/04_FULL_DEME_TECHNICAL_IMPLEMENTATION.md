# Full DeMe 技术实现：数据到单一生成模型

本节描述真实产生 P10 Full checkpoints 的实现。优先阅读 `code/full_finetune_train.py`、`code/official_patched_unet_2d.py`、`code/official_patched_task_vectors.py`、`code/official_patched_merge.py` 和 P10 训练配置副本。行号以归档脚本源版本为准；P06/P10 真实路径也登记在 `source_code_registry.csv`。

## 1. 数据进入训练

CIFAR-10 train parquet 先由 `prepare_cifar10_imagefolder.py` 转成 50K 图片的 ImageFolder。输入为 RGB 32×32 图像；P10 transform resize保持32、随机水平翻转、转 tensor 后归一化到扩散模型使用的 `[-1,1]`。`DataLoader` shuffled，`workers=0`，每支显式 generator seed `20261028`；训练/评估生成种子与训练 seed 是不同概念。FID reference 使用 CIFAR-10 train 50K的图像统计，不把 test split用于FID真实参考。

有效 batch 的名义配置：microbatch 16，gradient accumulation 4，即通常一个 optimizer update汇总64张图。实际 DataLoader每epoch 3,125 microbatches，不能被4整除；epoch尾部有少量不足64的update，P12有102次尾部仅累积一个microbatch的直接日志。P10 DeMe历史 trainer 也有epoch-tail，但无逐microbatch计数文件；不把P12的精确尾部数字冒充P10实测。

## 2. U-Net 和9个 Projection

固定 CIFAR DDPM是 `UNet2DModel`，输入/输出 `[B,3,32,32]`，timestep是长度B的整数向量。未插Projection主干参数35,746,307。`unet_2d.py::add_adapters`动态读取down/up channels，跳过含 `skip_conv` 的特殊 block；Projection是无bias的1×1卷积，对每个像素位置做相同通道矩阵映射，初值为单位阵。初始化后模型函数输出与未加Projection的Raw U-Net相同，identity probe max error 0。

| 序号 | Block位置 | C | C×C参数 |
|---:|---|---:|---:|
|1|Down 0|128|16,384|
|2|Down 1|256|65,536|
|3|Down 2|256|65,536|
|4|Down 3|256|65,536|
|5|Mid|256|65,536|
|6|Up 0|256|65,536|
|7|Up 1|256|65,536|
|8|Up 2|256|65,536|
|9|Up 3|128|16,384|
|合计|9层|—|491,520|

训练 Student共有36,237,827 trainable parameters。Teacher是同一分支起点的原始模型、冻结、eval/no-grad；Student的DeMe EMA是训练中的 shadow weights，不能和“预训练 EMA基座”混为一谈。

## 3. 前向扩散与预测损失

给干净图像 `x0∈R^(B×3×32×32)`，独立标准高斯噪声 `epsilon` 同形状。CIFAR scheduler有1000个训练步、linear beta `1e-4→0.02`、epsilon prediction。向量形式：

`x_t = sqrt(alpha_bar_t) * x0 + sqrt(1-alpha_bar_t) * epsilon`，`alpha_t=1-beta_t`。

U-Net得到 `epsilon_hat = student(x_t,t).sample`；主损失为所有元素均值 `MSE(epsilon_hat,epsilon)`。教师在完全相同的 `(x_t,t)` 上输出 `epsilon_teacher`，一致性项为 `MSE(epsilon_hat, epsilon_teacher)`。P10运行的默认final-output一致性直接约束Student的预测噪声与冻结Teacher的预测噪声；Mid feature一致性是源码可选分支，实际运行命令不是该分支。Teacher前向不建立梯度图，梯度经 `noise_loss + kd_loss` 回到Student。

## 4. Timestep专家和概率采样

四个半开区间：B0 `[0,250)`、B1 `[250,500)`、B2 `[500,750)`、B3 `[750,1000)`。全局 ratio `p=0.4`：每个microbatch有约40%概率从全局 `[0,1000)`采样，约60%概率从本专家区间采样。这不是每张图分别独立做Bernoulli。实际trainer先采 `floor(B/2)+1` 个t，再镜像补齐：局部为`low+high-1-t`，全局为`999-t`。例如B0若抽到局部 t=10，其镜像为239；这样一个batch对区间两端具有近似对称覆盖。与论文概率定义一致，但随机决策的batch组织由代码确定。

P10四支都从同一基座重新初始化，分别训练20,000次有效optimizer update。训练参数：effective batch名义64、LR 2e-4、AdamW `betas=(.95,.999), weight_decay=1e-6, eps=1e-8`、cosine schedule、warmup 500、FP32、EMA开启；训练配置与status记录了seed、更新数、硬件UUID。AdamW weight decay不是P13的L2-SP。

## 5. EMA、checkpoint和恢复

每次有效的optimizer step后推进`global_step`、学习率scheduler和模型EMA shadow；梯度累积期间不误计为多次有效更新。checkpoint定期保存accelerator完整状态（model、optimizer、scheduler、RNG/loader状态、EMA自定义状态），分支status在最终20K记录 SHA256。正式评估选取最终分支 EMA权重，计算 Task Vector；不是在线Student普通权重，也不是重新应用原始预训练EMA。

P10 Google分支seed为20261028；EMA P10亦从其VainF EMA基座独立启动，四支seed规则见 run_config。P12单模型使用独立seed 20261110；P13沿用分支seed 20261028。

## 6. Consistency loss的逐batch例子

取一个16张图microbatch：`x0:[16,3,32,32]`、噪声`epsilon:[16,3,32,32]`、时间`t:[16]`。生成`t`并将噪声加入`x0`形成`x_t`。Student输出噪声及中间feature；Teacher在no-grad下看同一`x_t,t`。计算两个标量MSE，反向传播`L_noise+L_consistency`；同一microbatch的梯度贡献缩放/累积，经过4个microbatch才由AdamW作一次常规有效更新。然后更新scheduler和Student EMA。该流程分别使用各分支自己的Student参数；Teacher保持基座功能。

## 7. Task Vector和四模型合并

对每个同一起点checkpoint计算：`tau_i = theta_i - theta_base`。比如一个标量权重的base值为2.0，四支专家对应2.2、1.8、2.1、2.3；task vectors为`+.2,-.2,+.1,+.3`。Equal merge `[.25]*4`将四个向量均值加回base，得到2.1。global scale `s`表示系数`w_i=s/4`，所以`theta(s)=theta_base+s*mean(tau_i)`；`s=0`为base，`s=1`即Equal，`s=.5`每支系数.125。

正式 P10 full merge前核对key、shape、dtype。整数/离散buffer不作浮点差分，保留base值。Local validation报告scale0严格恢复base，scale1等于Equal；公式最大绝对误差约4.77e-7。Full model merge为后处理；scale的事后选择不是训练算法。

## 8. 采样和FID：从噪声到分数

每批初始化`z~N(0,I)` `[B,3,32,32]`，scheduler按固定timestep循环：U-Net预测噪声，DDIM根据`alpha_bar_t`、预测的`x0`和`eta=0`更新至下一状态。P50使用本地leading 50-step列表。P100 legacy使用endpoint timetable及旧固定stride的prev行为；P100 corrected保持该时间列表但明确取列表下一项为prev。两者不是可混用的“100步DDIM”。最终tensor按固定RGB/uint8/PIL路径写32×32 PNG。FID从生成50,000 PNG提取InceptionV3 pool3 2048D特征，与CIFAR train 50K reference统计计算FID，使用pytorch-fid0.3.0。

小例子：初始随机noise并不等于“图片”；每个scheduler step用噪声预测来推算略少噪声的状态，重复50或100次才得到RGB图。50K意味着统计FID的生成样本数，不是训练步数。FID 9.151351对应nonEMA四分支Task Vector按每支.1875缩放、50K PNG、P50、固定reference的结果，能和相同协议的nonEMA Raw/Equal比较，不能与P100或论文数值直接作因果差异解释。

## 9. Pooled和L2-SP实现边界

Pooled是一个Student覆盖全timestep，保留noise+teacher consistency目标，不合并；总80K连续优化轨迹。L2-SP是P13独立overlay，在`noise+consistency`上增加`0.5*lambda*Σ(theta-theta0)^2`，λ=1e-6、全Student参数、不按参数数归一化，Teacher/EMA shadow/optimizer状态不参与该平方差。它是已有正则化与DeMe的组合实验，不宣称原创算法。
