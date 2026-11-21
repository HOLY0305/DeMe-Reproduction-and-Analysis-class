# P14 Master Archive 的 P15 增量补充

P14 归档及其 ZIP 均保持不变。本文件仅登记 P15 新增证据，供本机 ChatGPT Work 与 P14 合并阅读。

## 五项新增正式 FID-50K

| 单元 | 基座 / 模型 | 协议 | FID-50K | 相对同协议参照 | 归档 JSON |
|---|---|---|---:|---:|---|
| A1 | Google non-EMA Raw | P100 corrected | 10.6556376921 | 基准 | `evidence/p100/A1_nonema_raw_corrected_p100.json` |
| A2 | Google non-EMA DeMe Equal | P100 corrected | 8.5167714860 | vs A1 −2.1388662061 | `evidence/p100/A2_nonema_equal_corrected_p100.json` |
| A3 | VainF EMA DeMe scale 0.5 | P100 corrected | 4.4886572043 | vs EMA Raw 5.6104393031：−1.1217820988 | `evidence/p100/A3_ema_scale05_corrected_p100.json` |
| B1 | VainF EMA Min-SNR-5-DeMe Equal | P50 leading | 6.8813788954 | vs 原 DeMe Equal 6.6731304057：+0.2082484897 | `evidence/minsnr/p50/B1_equal/result.json` |
| B2 | VainF EMA Min-SNR-5-DeMe scale 0.5 | P50 leading | 5.4963107176 | vs 原 DeMe scale 0.5 5.4089827665：+0.0873279511 | `evidence/minsnr/p50/B2_scale05/result.json` |

五次评估均为 50K 样本，同一 CIFAR-10 train FID reference SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043` 和 pytorch-fid 0.3.0 / InceptionV3 pool3。A1/A2/A3 使用 corrected P100；B1/B2 使用 P50 leading。不得将不同协议混排。

P100 的 A1/A2 sampler SHA256 为 `65dd25b865a0ae339d900e353903afa0c4447eaf8981a04d910136068b2aacc9`，P11 evaluator SHA256 `a314e540d2e7ebf89092ab1efc191566249039add55c3e4f9469b29e50d8d545`。B1/B2 wrapper SHA256 `bab83d68a24607214c74e022056b775532d572df8752f4cc318b82917abdb3a6`，使用同一 P11 evaluator。P50 与 P100 scheduler 配置各有独立 hash，见 `data/evaluation_protocol_registry.json` 和每项 result JSON。

所有新结果均记录 3,125 个初始噪声 hash。11 组历史/本轮配对检查全部精确匹配，包含 Google A1/A2、EMA A3 与 P11 corrected P100，以及 B1/B2 分别与历史 EMA Raw、P10 Equal、P11 scale 0.5 P50。结果见 `evidence/noise_bank_pairing.json` 与 `evidence/p50_noise_bank_pairing.json`。

## Min-SNR-5-DeMe 训练补充

四支从同一 VainF EMA base 独立初始化，B0–B3 各完成 20K updates，总计 80K；seed 20261028，gamma 5。训练进程耗时 31,746.45 秒（8.818 GPU 小时）。四个最终 EMA checkpoint、两种预定 merge 权重、Task Vector 和 SHA 见 `03_MINSNR5_TRAINING_EVIDENCE.md`、`data/checkpoint_registry.json`。

Equal 与 scale 0.5 都比 Raw EMA FID 更低，但均未胜过原 DeMe 同系数模型；scale 0.5 结果也比历史最佳高 0.0873279511。结论限于一个固定 seed、当前训练预算和评价协议。Min-SNR 是既有 ICCV 2023 方法，本轮是方法组合验证，不主张新算法贡献。

## 机器可读资料与课程使用

新矩阵和差值位于 `data/p100_corrected_matrix.csv`、`data/p15_results.csv`、`data/minsnr_comparisons.csv`；模型与评估身份在 `data/checkpoint_registry.json`、`data/evaluation_protocol_registry.json`。完整验收阅读入口是 `00_ARTIFACT_INDEX.md`，结论是 `05_FINAL_RESEARCH_CONCLUSION.md`。

课程材料应将 P15 作为 P14 的后续补充引用，不改写或覆盖 P14 原件。Min-SNR-5-DeMe 不称为已验证的原创算法；单 seed FID 差异也不称为统计显著。
