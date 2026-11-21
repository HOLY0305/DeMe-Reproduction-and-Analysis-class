# Min-SNR-5-DeMe 正式 FID-50K 对照

## 评价条件与身份

B1、B2 使用 P50 leading 50-step DDIM，固定 CIFAR-10 train reference、`pytorch-fid==0.3.0` / InceptionV3 pool3/2048D、50,000 张 RGB 32×32 PNG、batch 16、seed rule `20261024 + batch_index`。两项都用同一 3,125-batch noise bank。

- P15 wrapper / sampler source SHA256：`bab83d68a24607214c74e022056b775532d572df8752f4cc318b82917abdb3a6`
- P11 sampling/FID evaluator SHA256：`a314e540d2e7ebf89092ab1efc191566249039add55c3e4f9469b29e50d8d545`
- EMA base scheduler config SHA256：`da5d9d26605d2aab854e8f2f2b26d3a407618de17b948bdb7d3846fb0561c7d3`
- FID reference SHA256：`c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`
- B1 model SHA256：`355c257d196d853d50b68ddbdaddbe93dd0c200e8c70313bbd78282563b602b9`
- B2 model SHA256：`a478281811ed154df3e419f6d5253fbf96a5ce26fdb64d28e66065bc4d6bfd2d`

Noise-bank verifier 对 B1、B2 分别与历史 EMA Raw P50、P10 DeMe Equal P50、P11 DeMe scale-0.5 P50 做了 3,125 个 batch hash 的直接比较；七项 P50 配对检查全部精确匹配。总审计见 `evidence/noise_bank_pairing.json`，P50 专项见 `evidence/p50_noise_bank_pairing.json`。

## 固定历史锚点和本轮结果

FID 越低越好。差值均按“本行 Min-SNR FID 减对照 FID”计算；正数表示本行较差。只将同一合并权重视为主要训练方法对照。

| EMA 基座模型 | 合并权重 | P50 FID-50K | 对比关系 | 差值 |
|---|---|---:|---|---:|
| Raw EMA | 不训练 | 7.0927834750 | 基础锚点 | — |
| 原 Full DeMe | Equal `[0.25]*4` | 6.6731304057 | 固定系数对照 | — |
| 原 Full DeMe | scale 0.5 `[0.125]*4` | **5.4089827665** | 历史最佳 | — |
| Pooled 80K | 单模型 | 8.0319464825 | 训练预算控制 | — |
| L2-SP-DeMe | Equal | 6.9587680169 | 既有训练改进组合 | — |
| L2-SP-DeMe | scale 0.5 | 5.8401328424 | 同系数训练改进对照 | — |
| Min-SNR-5-DeMe | Equal `[0.25]*4` | **6.8813788954** | vs Raw：−0.2114045796；vs 原 Equal：**+0.2082484897**；vs 历史最佳：+1.4723961289 | 未改善原 Equal |
| Min-SNR-5-DeMe | scale 0.5 `[0.125]*4` | **5.4963107176** | vs Raw：−1.5964727575；vs 原 scale 0.5：**+0.0873279511**；vs 历史最佳：+0.0873279511 | 未改善原 scale 0.5 |

B1、B2 均优于不训练的 Raw EMA，但分别比相同合并权重的原始 DeMe 高 0.20825 和 0.08733 FID。B2 比 Min-SNR Equal 低 1.385068 FID，但这同时改变了合并强度，不能作为 Min-SNR 训练本身优于原 DeMe 的证据。B2 也没有超过 P50 历史最佳 5.4089827665。

## 资源和执行记录

| 单元 | FID | 生成耗时 | FID 耗时 | 峰值 allocated / reserved | 样本 / noise hash |
|---|---:|---:|---:|---:|---:|
| B1 Equal | 6.8813788954 | 7,186.586 s | 78.048 s | 694.65 / 1,194 MiB | 50,000 / 3,125 |
| B2 scale 0.5 | 5.4963107176 | 7,408.456 s | 68.512 s | 694.65 / 1,194 MiB | 50,000 / 3,125 |

两项都运行在授权的 Tesla V100-SXM2-32GB UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。B1 首轮生成在 39,136 张后中断，日志未给出 traceback 或根因；利用 batch 完成标记和固定 seed 从已完成样本恢复，最终检查到 50,000 张、3,125 个 noise hash 并成功计算 FID。B2 无中断，正常完成。完整命令、日志、GPU 快照、progress 和 JSON 分别保存在 `evidence/minsnr/p50/B1_equal/` 与 `evidence/minsnr/p50/B2_scale05/`。

## 判断边界

Min-SNR-5 训练目标确实按预定公式改变，四专家各完成 20K 更新，但本轮两种固定合并尺度均未胜过同系数原 DeMe。单一训练 seed 不能估计训练方差；FID 的同噪声配对减少了生成样本差异，不等于训练 seed 统计检验。Min-SNR 是既有 ICCV 2023 方法，本轮是其与 DeMe 的组合验证，不构成已证实的原创算法贡献。
