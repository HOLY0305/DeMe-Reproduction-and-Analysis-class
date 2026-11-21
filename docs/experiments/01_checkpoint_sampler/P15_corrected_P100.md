# Corrected P100 矩阵补全

## 固定协议

本目录的 A1–A3 均使用 P11 的 endpoint 100-step DDIM 时间表、相邻采样 timestep 更新规则、`eta=0`、epsilon prediction、相同的 CIFAR-10 train 50K reference、`pytorch-fid==0.3.0` / Inception pool3 2048D、50,000 张 RGB 32×32 PNG、batch 16，以及 `20261024 + batch_index` 的初始噪声种子规则。采样器源文件 SHA256 为 `65dd25b865a0ae339d900e353903afa0c4447eaf8981a04d910136068b2aacc9`，P11 正式 sampler SHA256 为 `a314e540d2e7ebf89092ab1efc191566249039add55c3e4f9469b29e50d8d545`，reference SHA256 为 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。

所有新评估在 100 个 transition 上均记录 `transition_audit.adjacent_transition_mismatch_count = 0`，终步 `t=0 -> prev_timestep=-1` 使用 `final_alpha_cumprod`。旧 endpoint 固定 stride 的 9 个错位保留在独立的 `legacy_transition_audit` 字段；本轮结果没有使用该旧更新规则。

Google Hub scheduler 原始文件只显式记录 beta schedule、clip 和 variance 等参数，缺省 `prediction_type` 等字段由本地 Diffusers 默认值解释。为和已验证的 P11 corrected sampler 保持一致，A1、A2 共享同一个显式 P11 EMA scheduler 配置文件（SHA256 `a016364e7700d50d4e6400cf3b3bc161ef65ad1fbd75fa32efb4a35d42286066`）；其 1000-step linear beta、`clip_sample=true`、epsilon prediction、terminal alpha 等有效设置与 Google 原始配置及运行时默认值相容。每项结果 JSON 同时保存了原始模型身份和实际评估 scheduler 身份，避免把配置来源混为一谈。

## FID 矩阵

FID 越低越好。粗体为本轮新增；历史值直接复用原始结果 JSON。

| 基座 | 模型 | P50 FID-50K | P100 corrected FID-50K | P100 来源 |
|---|---|---:|---:|---|
| Google non-EMA | Raw | 13.363528 | **10.655638** | 本轮 A1 |
| Google non-EMA | DeMe Equal | 9.640909 | **8.516771** | 本轮 A2 |
| VainF EMA | Raw | 7.092783 | 5.610439 | P11 |
| VainF EMA | DeMe Equal | 6.673130 | 5.444441 | P11 |
| VainF EMA | DeMe scale 0.5 | 5.408983 | **4.488657** | P50=P11；P100 本轮 A3 |

同一 Google 基座、协议和噪声 bank 下，A2−A1 = **−2.138866 FID（相对 Raw −20.07%）**；这是固定模型下的配对样本比较，尚不代表不同训练种子的方差。EMA Equal 的 corrected P100 与 Raw 差值（历史 P11）为 −0.165998（−2.96%）。EMA scale 0.5 的 A3 相对 EMA Raw 为 −1.121782（−19.99%）、相对 Equal 为 −0.955784（−17.56%）FID；scale 0.5 是根据既有 P50 结果预先固定的，不能据此声称在 corrected P100 上独立选出了最优尺度。P50 与 P100 corrected 的绝对分数不能用于单独估计“步数效应”，因为两协议的 timestep 路径不同。

## A1/A2 运行证据

| 单元 | FID | 模型 SHA256 | 采样耗时 | FID 耗时 | 初始噪声哈希 | 转移错位数 |
|---|---:|---|---:|---:|---:|---:|
| A1 Google non-EMA Raw | 10.6556376921 | `1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f` | 6,790.162 s | 77.885 s | 3,125 | 0 |
| A2 Google non-EMA DeMe Equal | 8.5167714860 | `3dc80ee8d85a2c3ff2ab859ce2695836684794f3a01731e531291c46612b206f` | 7,073.768 s | 89.558 s | 3,125 | 0 |
| A3 VainF EMA DeMe scale 0.5 | 4.4886572043 | `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2` | 7,019.619 s | 69.358 s | 3,125 | 0 |

A1/A2 结果分别保存在：

- `runs/evaluations/ema_raw_P100_corrected_confirm50000_seed20261024/result.json`
- `runs/evaluations/scale_s1p0_P100_corrected_confirm50000_seed20261024/result.json`

每项的完整 PNG、噪声哈希和日志保留在其 Linux 原始运行目录；不会打包海量图片。

## A3 状态

A3 使用 P11 EMA 四专家的固定 scale-0.5 合并模型（完整 SHA256 `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`），结果路径：

`runs/evaluations/scale_s0p5_P100_corrected_confirm50000_seed20261024/result.json`

实测 FID 为 **4.4886572043**。A3 与 P11 EMA Raw、Equal corrected P100 的 3,125 个初始噪声 hash 均逐批完全相同；reference、采样程序和 100 个 adjacent transitions 与 P11 corrected 协议一致。FID 比较只支持这些固定 checkpoint、固定采样银行下的观察，不提供跨训练 seed 的不确定性估计。scale=0.5 是先前 P50 结果确定的固定候选，不是本轮对 corrected P100 搜索所得。
