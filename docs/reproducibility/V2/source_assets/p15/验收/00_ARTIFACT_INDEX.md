# P15 补充实验验收索引

**状态：完成。** A1–A3 corrected P100 与 B1–B2 Min-SNR P50 五项正式 FID-50K 全部完成；Min-SNR-5 四个专家各完成 20K updates。模型、评估协议和噪声 bank 均有原始证据。没有启动额外训练或评价；P14 Master Archive 原件未修改。

## 结果摘要

- Google non-EMA corrected P100：Raw `10.6556376921`；DeMe Equal `8.5167714860`，相对 Raw 改善 `2.1388662061` FID。
- VainF EMA corrected P100：Raw `5.6104393031`；DeMe Equal `5.4444408311`；DeMe scale 0.5 `4.4886572043`。Scale 0.5 从历史 P50 结果预先固定。
- Min-SNR-5-DeMe Equal P50：`6.8813788954`，比原 DeMe Equal `6.6731304057` 高 `0.2082484897` FID。
- Min-SNR-5-DeMe scale 0.5 P50：`5.4963107176`，比原 DeMe scale 0.5 / 历史最佳 `5.4089827665` 高 `0.0873279511` FID。
- Min-SNR 四支训练总计 80K 更新、31,746.45 秒（8.818 GPU 小时）。该组合实验没有优于同系数原 DeMe；单训练 seed 不支持普适或显著性主张。
- P100 与 P50 noise bank 检查共 11 组，全部逐批 3,125/3,125 精确匹配；P100 相邻 timestep 转移 mismatch 为 0。

## 阅读顺序

1. `01_CORRECTED_P100_MATRIX.md`：两基座 corrected P100 补充结果。
2. `02_MINSNR5_METHOD_AND_IMPLEMENTATION.md`：Min-SNR-5 公式、实现和必要预检。
3. `03_MINSNR5_TRAINING_EVIDENCE.md`：四支 20K 训练、checkpoint、资源和代码证据。
4. `04_MINSNR5_FID50K_COMPARISON.md`：两项 P50 FID-50K 和同系数对照。
5. `05_FINAL_RESEARCH_CONCLUSION.md`：结果解释、限制与课程表述。
6. `06_P14_ARCHIVE_HANDOFF_ADDENDUM.md`：交给本机 Work 的 P14 增量说明。

## 文件与数据

| 路径 | 用途 |
|---|---|
| `data/p15_results.csv` / `.json` | 五项新增正式 FID 及原始结果路径、证据副本、checkpoint/evaluator hash。 |
| `data/p100_corrected_matrix.csv` | P50 锚点与 corrected P100 两基座矩阵。 |
| `data/minsnr_comparisons.csv` | Raw、DeMe、Pooled、L2-SP、Min-SNR P50 对照及差值。 |
| `data/checkpoint_registry.json` | Google/VainF 基座、四个 Min-SNR 专家和两个合并模型。 |
| `data/evaluation_protocol_registry.json` | P50 / corrected P100 配置、hash 和 reference。 |
| `data/evidence_registry.csv` / `.json` | 归档包内证据文件索引。 |
| `evidence/p100/` | A1–A3 原始 FID JSON、采样审计与 A 组噪声配对。 |
| `evidence/minsnr/` | 公式/预检、四支训练日志、命令、状态、checkpoint 与合并记录。 |
| `evidence/minsnr/p50/B1_equal/`、`B2_scale05/` | B1/B2 完整轻量评估证据，不含生成图片。 |
| `evidence/noise_banks/` | 新增和历史 50K noise-bank 哈希及 manifest。 |
| `evidence/noise_bank_pairing.json`、`p50_noise_bank_pairing.json` | 11 组精确配对核验。 |
| `code/` 与 `evidence/code_manifest.json` | 本轮必要脚本和副本 SHA256。 |

## 原始资产

- 新 FID 的生成图像、实际结果 JSON、进度、命令和日志原始位置：`../runs/evaluations/`。验收副本集中在 `evidence/`。
- Min-SNR 训练与 checkpoint 原始位置：`../runs/minsnr5_full_finetune/` 和 `../runs/merge_models/`；模型大文件不进入 ZIP。
- 训练使用已授权 Tesla V100-SXM2-32GB：`GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。

## 证据边界

FID 数值、样本数、模型 hash 和噪声哈希来自原始 JSON/历史 hash 文件；训练完成来自四支状态、日志和 checkpoint SHA。P100/P50 协议不可混用，legacy P100 不进入本表。B1 生成曾在 39,136 张时中断一次，原因未由日志确定；从完成 batch 恢复后得到完整的 50K 结果。没有跨训练 seed 方差估计。P14 文件未修改。
