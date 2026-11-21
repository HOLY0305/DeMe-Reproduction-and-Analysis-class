# EMA Task Vector 合并强度诊断

## 方法与预设规则

固定 P10 VainF EMA base 与四个 20K Full DeMe 专家，从同一 EMA base 计算 `tau_i = theta_i - theta_base`，使用 `theta(s) = theta_base + s * mean(tau_i)`。仅评估预先锁定的 `s={0, 0.5, 0.75, 1}`，其中 `s=0` 是 Raw EMA，`s=1` 是 P10 Equal。合并权重分别是 `[0]*4`、`[0.125]*4`、`[0.1875]*4` 和 `[0.25]*4`。

执行前的合并检查见 [`../runs/merge_models/merge_registry.json`](../runs/merge_models/merge_registry.json)：base 与四分支的 state keys/shapes/dtypes 匹配；scale 0 重建误差为 0；scale 1 与 P10 Equal 337 个 state tensors 完全一致；scale 0.5/0.75 的浮点公式最大绝对差为 `4.77e-7`。固定噪声下，scale 0 模型和不含 Projection 的 Raw EMA U-Net 输出完全一致（max/mean absolute error 为 0）。模型与源 Checkpoint SHA256 也在 registry 中。

## 4,992 张探索 bank

P50 使用本地 leading 50-step DDIM；P100 legacy 使用 P9 冻结 endpoint timetable 与旧 scheduler stride 行为。每组生成 4,992 张（batch 16 的最大整倍数不超过 5,000），seed `20261109`，每个 batch 使用 seed+batch index。四个强度在每个协议下逐 batch 初始 noise SHA256 全部一致；探索 bank 和历史 seed `20261024` 的 P50 50K bank 的前 312 个 batch hash 全部不同。图像值域、RGB 32×32 PNG、FID reference 与 `pytorch-fid==0.3.0` / Inception pool3 2048D 统一。故此处只在同一协议、同一 4,992 noise bank 内比较，不把探索 FID 直接当成 50K 结果。

| 协议 | `s=0` Raw | `s=0.5` | `s=0.75` | `s=1` Equal | `s=.5 − Equal` | `s=.75 − Equal` |
|---|---:|---:|---:|---:|---:|---:|
| P50 | 11.937587 | 10.247108 | 10.583609 | 11.648460 | −1.401352 | −1.064850 |
| P100 legacy | 9.205626 | 8.900033 | 9.143389 | 9.696591 | −0.796558 | −0.553201 |

相对 Raw，P50 的 `.5/.75/1` 分别为 −1.690479/−1.353977/−0.289127；P100 legacy 分别为 −0.305593/−0.062237/+0.490964。不同采样协议的绝对 FID 不直接相减归因。

机器可读的选择规则和结果见 [`../evidence/scale_exploration_summary.json`](../evidence/scale_exploration_summary.json)，每项原始结果及噪声 hash 索引见 [`../runs/evaluations/`](../runs/evaluations/) 下相应任务目录。

## 按预注册规则选择确认项

规则要求候选比 Equal 至少低 0.50 FID，且不比 Raw 高超过 0.25；每协议最多确认一个。若两个候选相差不超过 0.25，则选择较保守的 `s=0.75`。

- **P50 选择 `s=0.5`：** `.5`、`.75` 均满足门槛；两者相差 0.3365，因此预注册规则选择探索 FID 较低的 `.5`。
- **P100 legacy 选择 `s=0.75`：** `.5`、`.75` 均满足门槛，FID 相差 0.2434（小于 0.25），按规则选 `.75`。

以上选择已用历史固定 50K bank（seed `20261024`）确认。新生成候选与既有 Raw/Equal 使用同一初始噪声规则；不重跑既有 Raw/Equal。P50 与 P100 新候选分别和各自协议下历史 Raw/Equal 的 3,125/3,125 batch noise hashes 完全一致。

### 50K 确认

| 协议 | Raw `s=0` | Equal `s=1` | 预选缩放候选 | 候选 − Raw | 候选 − Equal |
|---|---:|---:|---:|---:|---:|
| P50 leading | 7.092783 | 6.673130 | `s=0.5`: **5.408983** | −1.683801 | −1.264148 |
| P100 legacy endpoint | 4.393660 | 4.731531 | `s=0.75`: **4.264826** | −0.128834 | −0.466705 |

P50 `s=0.5` 的正式候选权重为 `[0.125,0.125,0.125,0.125]`，合并模型 SHA256 `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`。50K 生成耗时 `7,560.44 s`，FID 提取与计算 `151.09 s`；授权 V100 峰值 allocated/reserved 为 `694.65/1,194 MiB`。结果 JSON：[`../runs/evaluations/scale_s0p5_P50_confirm50000_seed20261024/result.json`](../runs/evaluations/scale_s0p5_P50_confirm50000_seed20261024/result.json)。其噪声哈希与 P8 EMA Raw (`7.092783`) 及 P10 EMA Equal (`6.673130`) 各自 3,125/3,125 完全相同；reference SHA 也相同，机器核验在 [`../evidence/scale_confirm_p50_noise_bank_match.json`](../evidence/scale_confirm_p50_noise_bank_match.json)。因此，对这一个 EMA 专家集合与训练轨迹，减弱全局 Task Vector 强度从 `1.0` 降到 `0.5` 的方向性收益在独立于探索 bank 的 50K bank 上保持；不能据此称 `.5` 是普适最优系数，也不能当作跨训练种子的统计结论。

50K 结果是固定生成样本集合上的 FID 点估计；本轮没有对 Inception 特征做 bootstrap 区间。相同初始噪声确保生成条件配对，但不等同于训练 seed 重复或训练过程方差。

P100 legacy 的 `.75` 候选模型 SHA256 为 `20e2e0629ff799d734c635b9a29309530f715fd22c1df70c7e420c3027e11403`，50K 生成耗时 `7,489.13 s`，FID 提取与计算 `225.49 s`，峰值 allocated/reserved 为 `694.65/1,194 MiB`。候选与 P9 EMA Raw、P10 EMA Equal 的 3,125 个噪声 batch hash 均逐项完全一致，reference SHA 也相同，核验在 [`../evidence/scale_confirm_p100_legacy_noise_bank_match.json`](../evidence/scale_confirm_p100_legacy_noise_bank_match.json)。原始 JSON：[`../runs/evaluations/scale_s0p75_P100_legacy_confirm50000_seed20261024/result.json`](../runs/evaluations/scale_s0p75_P100_legacy_confirm50000_seed20261024/result.json)。

## EMA 与 non-EMA 的 scale 判断

历史 P5 non-EMA Scale-matched `s=.75` 在 P50 50K 为 `9.151351`，优于 non-EMA Equal `9.640909`。本轮 EMA 在 P50 测试的两个缩放候选中，探索选择 `s=.5`，并在 50K 确认优于 Equal。它提示 EMA 这组专家也许需要更弱的合并幅度；但 P5 没有在同一 non-EMA 专家组上评估 `.5`，本轮也没有测试 EMA `<.5`。因此不能比较两组“最优 scale”，只能说 EMA `.5` 和 non-EMA `.75` 两个已测固定点都胜过各自 Equal。P100 EMA 的确认候选为 `.75`，更说明候选强度依赖采样协议与所测网格；P100 corrected 下 `.75` 仅有 4,992 张探索结果。

## 当前解释

四个 timestep 专家沿同一平均方向合并时，EMA 的 `s=1` 在 P50、P100 legacy 的 4,992 张探索中均不如较小预设强度。两个选中的缩放候选都在独立 50K bank 上优于 Equal：P50 `s=.5` 相对 Equal 低 `1.264148`，P100 legacy `s=.75` 低 `0.466705`。所以“对这组已训练 EMA 专家，Equal 总体合并强度偏大”得到两个固定协议下的候选确认支持。P100 corrected 下 Equal/Raw 的 50K 排序已反转，且 `.75` 只有 4,992 张方向结果；不能把 legacy 的 `.75` 50K 值外推给 corrected 协议。所有结果仍只有一个固定训练轨迹和一个 50K 噪声 bank，scale 在独立探索样本上选择；不构成训练种子统计结论或普适最优强度。
