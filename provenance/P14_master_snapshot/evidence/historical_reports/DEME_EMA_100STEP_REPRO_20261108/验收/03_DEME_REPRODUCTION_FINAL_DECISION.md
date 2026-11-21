# DeMe-P9：复现范围与最终决策

## 四个核心问题

### 1. VainF EMA 的 4.5 是否复核成功？

**基本复核成功。** 使用可追溯到 VainF/Diff-Pruning EMA release 的模型和 Discussion #10 所链接源码路径重建 100-step Diffusers DDIM，FID-50K 得到 **4.393660**，比帖子约 4.5 低 0.10634。50K 初始噪声与 P8 EMA-50 实验的 3,125 个 batch hash 全部一致。

结论是“公开 EMA + 该公开采样源码路径在本地协议下得到约 4.39”，不是“历史作者机器上的完整评估逐字节复现”。评论里没有当年完整命令、FID stats hash 和原始日志；P9 采用 batch16、P8 配对 seed bank，与链接 shell 的 batch128/seed0 默认值不同。

### 2. 7.09 到 4.39 是否来自采样协议？

**在这两份固定 EMA 模型评估中，差异来自采样协议的改变。** 两次使用相同 EMA 文件、相同 50K noise bank、相同 FID reference 和 `pytorch-fid==0.3.0`。P8 EMA leading-50 的 7.092783 到 P9 endpoint-uniform-100 的 4.393660，变化为 **−2.699123**。

不能把全部变化归因于“步数从 50 增至 100”：同时改变了 timestep 端点和列表间隔；P9 timetable 有 9 个转移与 scheduler `step()` 的固定 `t−10` prev 计算不一致。P9 保留该公开行为，未另跑数学修正版本。

### 3. 13.36 到论文 4.42 的差距如何解释？

本地实测链条为：

| 变化 | FID 变化 | 解释边界 |
|---|---:|---|
| Hub non-EMA DDIM-50 → VainF EMA DDIM-50 | 13.363528 → 7.092783（−6.270744） | 两份公开导出权重差异很大，但没有原始 TensorFlow checkpoint hash 证明它们是同一步的 EMA/non-EMA 配对，因此不是纯 EMA 因果消融 |
| 同一 VainF EMA、DDIM-50 → source-audited DDIM-100 | 7.092783 → 4.393660（−2.699123） | 完全配对 noise bank；是固定权重的真实采样协议对照 |

两项结果在数值上足以覆盖 13.36 到 4.42 的距离；P9 与 4.42 相差仅 −0.02634。但这不能证明 DeMe 作者当时使用了 P9 的权重和程序。VainF 本地 Inception/FID 源码与 pytorch-fid 0.3.0 的 Inception 实现相符；目前没有证据显示本地 Inception 实现是主要问题。VainF 当年用于 4.5 的 FID `.npz` 未公开，因此 reference stats 是否逐文件相同仍未知。

### 4. 本地 Full DeMe 9.15 与论文 3.51 还差什么？是否再从 EMA 训练？

论文 Table 1 的 DeMe after-merge 是 **3.51**，before-finetuning 的 **4.42 标为引用结果 [15]**；论文补充细节说明 DDPM 主实验使用 50-step DDIM、最终评价生成 50K 图像，合并候选搜索用 5K FID。CIFAR 技巧消融另明确使用 100-step DDIM。论文没有公开精确 timestep/prev-timestep 表、FID stats hash、当年 CIFAR base checkpoint 文件 hash，也没有在 P9 可核实的公开材料中给出 projection 每层通道配置和 CIFAR merge 最优系数。

本地 P5 最佳 Full DeMe FID 9.151351 来自另一套已完成训练：Hub non-EMA 初始化、9 个 CIFAR Channel-wise Projection（总参数约36.24M，而论文表中为36.80M）及本地合并筛选；P9 的 4.393660 是**未经 DeMe 微调的 EMA base**。这两个数不能直接比较成 DeMe 方法收益。其余已知/未知条件如下：

| 条件 | 本地现状 | 论文公开信息 | 判断 |
|---|---|---|---|
| 基座权重 | 原 Full DeMe 用 Hub non-EMA；P9 用 VainF EMA | CIFAR 分支具体权重/hash 未发布 | 已确认权重来源不同；不能断言论文一定用了 P9 EMA |
| Projection | 9 层，36.24M | 表格报36.80M；可核实插入细节不足 | 已确认参数量有差异，剩余配置未知 |
| 主评估样本量 | 本地50K | 论文50K | 相同数量 |
| DDIM步数 | Full DeMe 本地50步 | 主DDPM实验50步；消融100步 | 主步数相同，但准确 timetable 不明 |
| FID代码/reference | pytorch-fid 0.3.0，本地 CIFAR train stats hash 固定 | VainF 4.5 stats 文件 hash未公开；论文精确 stats 未确认 | 实现可比性较强，reference 文件身份未知 |
| 合并搜索 | 本地5K候选筛选，产生本地系数 | 论文说明5K候选搜索后报告50K | 搜索规模相同；精确网格、系数及 CIFAR权重未确认 |

**决策：本轮不立即再跑四支 EMA-base DeMe，也不继续盲目追逐 3.51。** P9 已把原始基座的差距从“本地 raw 13.36 vs 论文 4.42”推进到“公开 EMA、源代码 100-step 路径下 4.3937”；最大的剩余复现未知项是 DeMe 训练所用精确初始化、projection 和 merge 配置。没有作者确认时，新的 EMA-base 四支训练只能作为一项新的初始化敏感性实验，不能变成严格复现证明。

因此建议把现有 Full DeMe 明确称作 **CIFAR-adapted DeMe full-finetuning baseline**，转入课程改进/科研问题。只有在课程明确要求检查 EMA 初始化效应，或作者提供 checkpoint/config 证据后，再做一次单独标注的 EMA-init 4×20K 对照；不得覆盖现有 baseline，也不应把它预先称为复现 3.51。

## 复现结论分类

- **已复核：** VainF EMA checkpoint 的 100-step endpoint-uniform Diffusers 采样路径；在本地固定评估协议下 FID-50K=4.393660，与论坛约4.5接近。P8/P9 初始噪声 bank 完全匹配。
- **已知差异：** 本地配对 RNG/batch 与论坛 launcher 默认值不同；正式 DeMe 的9层 projection 与论文36.80M有差距；本地 Full DeMe 基座是 Hub non-EMA，而 P9 使用公开 VainF EMA。
- **仍未知：** DeMe 论文精确 CIFAR initialization 文件/hash、作者原始 FID reference `.npz`、完整 timestep/prev 更新、projection层通道和 exact merge coefficient。
- **不能声称：** P9 的4.3937证明 DeMe 3.51；P9 不是经过四支 finetuning 的 DeMe 权重，也不能据此推出新的分支训练策略。

## 公开来源

- [HF Discussion #10：VainF 账号公开报告 100-step DDIM/50K/FID≈4.5并链接复核脚本](https://huggingface.co/google/ddpm-cifar10-32/discussions/10)
- [VainF 2023-09 链接脚本](https://github.com/VainF/Diff-Pruning/blob/9f3a3abdd55969b3241f7d15a0c746ebe32dc1c0/scripts/sample_ddpm_cifar10_pretrained.sh)
- [DeMe 论文 v2：Table 1、数据和指标、DDIM步数及FID搜索细节](https://arxiv.org/html/2410.06664v2)

所有本地数字以 `02_EMA_100STEP_50K_RESULT.md`、P9 formal result JSON、P8 EMA-50 result JSON 和原始 run log 为准。
