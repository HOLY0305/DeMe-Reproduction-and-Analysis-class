# 训练、采样与 FID 协议

## 训练设置登记

| 项目 | P10 Full DeMe（Google/EMA两基座） | P12 Pooled | P13 L2-SP-DeMe |
|---|---|---|---|
| Student结构 | 完整CIFAR U-Net + 9 identity Projection | 同左，单模型 | 同左，四分支 |
| 每模型更新 | 4×20K分支 | 1×80K连续 | 4×20K分支 |
| timestep | 单支区间，p=.4全局 | 四区间均匀选择后p=.4全局/局部 | P10分支定义 |
| batch | 名义effective64，16×4 accumulation | 同左 | 同左 |
| optimizer | AdamW β(.95,.999), wd1e-6, eps1e-8 | 同P10 | 同P10；另加L2-SP |
| LR/scheduler | 2e-4, cosine, warmup500（每支） | 2e-4, 单条80K cosine，warmup500 | 2e-4, 每支独立20K cosine/warmup500 |
| 精度/Teacher/EMA | FP32；冻结Teacher；model EMA | 同左 | 同左 |
| seed | 各支20261028 | 20261110 | 各支20261028；λ=1e-6 |

论文写CIFAR每支20K、batch64、LR2e-4、p=.4；代码实际使用的cosine/500 warmup和optimizer细节属于本地锁定实现，不要将论文未明确的细项都归于论文。

## 数据和随机规则

训练使用`uoft-cs/cifar10`固定revision的train 50K ImageFolder，32×32 RGB。FID reference从同一train split通过pytorch-fid0.3.0建立。seed按每次流程配置记录。正式生成评估通常使用sample seed `20261024`，每batch seed `20261024+batch_index`，batch size16，共3,125 batches。same noise hash的比较须由sidecar核对，不仅凭seed相同就断言配对。

`data/all_experiments.csv`中提供事件实际样本数和JSON证据路径。正式50K、5K筛选、4,992探索和256探针单独标注。合并网格选择在一个bank上进行，随后用独立50K bank确认；经过选择的值有模型选择偏差，不是未筛选估计。

## P50 leading DDIM

P50是本地原始的leading 50-step DDIM轨迹，1000训练步、linear beta、epsilon prediction、eta=0、clip_sample按固定scheduler配置。核心Raw/Full DeMe、P10 EMA与Pooled的P50使用同样图像格式、reference和pytorch-fid。P8/P10/P11 scale/P12/P13相关50K结果在对应记录中有逐batch noise hash；新P11 scale候选和P10同噪声bank时达到3125/3125匹配。

## P100 legacy endpoint

P9/P10“公开100步”路径以endpoint linspace timetable为准，典型头尾为`[999,989,979,969,...,20,10,0]`。旧scheduler `step()`某些版本用固定stride计算prev，而非实际schedule列表的下一项；P11确认9处差1：

`(949:939→938),(838:828→827),(727:717→716),(616:606→605),(505:495→494),(394:384→383),(283:273→272),(172:162→161),(61:51→50)`。

因此P100 legacy在本项目内单独命名；它可用于复述早期公开协议结果，但不是数学上完全自洽的相邻采样序列。

## P100 corrected

P11保留完全相同的100个endpoint时间点、beta/alpha、epsilon、clip、eta=0，只让每个DDIM step的`prev_timestep`等于列表真正下一项；末步采用scheduler `final_alpha_cumprod`。100个transition mismatch=0。固定noise probe中legacy/corrected结果像素有明显差异；FID排序改变，所以旧/新结果不混表、不直接把绝对差当“只增加步数”的效果。

## FID生成和计算

- 真实参考：固定CIFAR train50K npz，SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。
- 生成：RGB 32×32，固定脚本输出PNG，50,000张为主评估。
- 特征：`pytorch-fid==0.3.0`、InceptionV3 pool3 2048D。
- FID JSON记录模型/脚本/reference hashes、timestep、seed、噪声hash、生成时间、FID时间和可得的CUDA peak。
- 本地Raw 50K使用官方DeMe CIFAR stats重算同批PNG，结果只变约+0.003054；这排除了“stats切换能独立解释8.94差值”的说法，但没有证明论文评估与本地预处理等价。
- P7 Raw DDPM诊断发现固定同噪声FP32 pipeline和本地pipeline首步/输出一致；官方DeMe入口的FP16与本地正式FP32单图像素差很小（max1、mean约.171），无50K精度对照，故对FID的影响未知。

## 比较的边界

严禁把P50、P100 legacy、P100 corrected混成一个协议；不能拿5K去和50K直接比较绝对值；同seed不自动证明noise逐样本匹配；noise配对只控制生成抽样，不估计训练seed方差。FID与真实train split reference绑定，论文reference/protocol有未公开部分，非论文数值严格复现。
