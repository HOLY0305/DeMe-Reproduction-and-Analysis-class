# Pooled 与 DeMe 的正式 FID-50K 对照

FID 越低越好。两项 Pooled 结果均使用 update-80,000 的最终 EMA 权重；固定 CIFAR-10 train 50K reference（SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`），pytorch-fid 0.3.0 / InceptionV3 pool3 2048D，各生成 50,000 张 RGB 32×32 PNG。

## 结果矩阵

| VainF EMA 基座 | P50 leading DDIM | P100 corrected DDIM |
|---|---:|---:|
| Raw | 7.092783475 | 5.610439303 |
| DeMe Equal | 6.673130406 | 5.444440831 |
| DeMe scale=0.5 | 5.408982766 | 未做正式 50K |
| **Pooled 80K** | **8.031946483** | **6.798354935** |

Raw P50、DeMe Equal、DeMe scale=0.5、corrected P100 Raw/Equal 均直接复用 P8/P10/P11 的已完成 JSON 和生成结果，没有重跑旧锚点。P11 的 legacy P100 scale=0.75 结果不属于 corrected P100，不纳入此表。

## 差值

| 协议 | Pooled − Raw | 相对 Raw | Pooled − DeMe Equal | 判断 |
|---|---:|---:|---:|---|
| P50 | `+0.939163` | `+13.24%` | `+1.358816` | Pooled 差于 Raw 和 DeMe Equal |
| P100 corrected | `+1.187916` | `+21.17%` | `+1.353914` | Pooled 差于 Raw 和 DeMe Equal |

P50 下 Pooled 比已评估的 scale=0.5 DeMe 高 `2.622964` FID。该 scale 是已有选择后的性能参照，不能作为纯专家化效应的单变量对照。

## 配对与采样协议核对

Pooled 评价 seed 为 `20261024`，每个 batch 使用 CUDA generator seed `20261024 + batch_index`，batch size 16。两项各记录 3,125 个初始噪声 hash：

- Pooled P50 与 P8 EMA Raw、P10 DeMe Equal、P11 scale=0.5：逐 batch **0/3,125 hash 不同**。
- Pooled corrected P100 与 P11 corrected Raw、DeMe Equal：逐 batch **0/3,125 hash 不同**。
- 所有结果使用相同 FID reference hash。P50 为固定 leading 50-step DDIM；P100 使用 P11 的 100 个 endpoint timestep，但每步将 `t_prev` 修正为序列的下一 sampled timestep。P100 transition audit 为 100 对、错位 0；legacy 规则原有 9 处错位。terminal alpha 使用 `scheduler.final_alpha_cumprod`，eta=0。
- Pooled P50 与 P100 的采样时间分别为 `7,702.14s` 和 `7,231.81s`；FID 计算分别为 `93.47s` 和 `93.35s`。评价 peak allocated/reserved 均约 `695/1,194 MiB`。GPU UUID 均为授权的 `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。

两项 Pooled 结果的模型 SHA256 均为 `becf1dd5774a99fa039132067f6f546ed38473e5ef752b066eb5cdcb1ae94dfa`。结果 JSON 还记录 sampler、scheduler、reference 和 evaluator 哈希，完整 timestep 与设备信息。

## 原始记录位置

- Pooled P50：[`../runs/evaluations/pooled80k_p50_50000_seed20261024/result.json`](../runs/evaluations/pooled80k_p50_50000_seed20261024/result.json)、[`noise_bank_hashes.json`](../runs/evaluations/pooled80k_p50_50000_seed20261024/noise_bank_hashes.json)、[`run.log`](../runs/evaluations/pooled80k_p50_50000_seed20261024/run.log)。
- Pooled P100 corrected：[`../runs/evaluations/pooled80k_p100_corrected_50000_seed20261024/result.json`](../runs/evaluations/pooled80k_p100_corrected_50000_seed20261024/result.json)、[`noise_bank_hashes.json`](../runs/evaluations/pooled80k_p100_corrected_50000_seed20261024/noise_bank_hashes.json)、[`run.log`](../runs/evaluations/pooled80k_p100_corrected_50000_seed20261024/run.log)。
- 历史对照 JSON：P10 [`ema_deme_equal_p50`](../../DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/evaluation/ema_deme_equal_p50/result.json)；P11 Raw/Equal corrected P100 与 scale 0.5 P50 位于 `deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/evaluations/`。

## 可比性边界

同一协议内 Raw、Equal 与 Pooled 使用相同噪声 bank、reference、图像数和 FID 实现。Pooled 与 DeMe 匹配总名义 optimizer updates 和 batch，但单模型是一条 80K cosine/一个 AdamW state；DeMe 是四条独立 20K cosine/四个 AdamW state。DataLoader epoch 边界还产生少数较小的累积更新（细节见训练证据）。因此这是预算匹配的单种子方法对照，不是优化器轨迹完全相同或跨 seed 统计检验。
