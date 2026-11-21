# DeMe P12 产物索引

## 结论速览

唯一一条 EMA 基座 Pooled DeMe-objective 训练已完成 80K optimizer updates。最终 EMA checkpoint SHA256：`becf1dd5774a99fa039132067f6f546ed38473e5ef752b066eb5cdcb1ae94dfa`。

| 比较 | P50 leading DDIM | P100 corrected DDIM |
|---|---:|---:|
| EMA Raw | 7.092783 | 5.610439 |
| EMA DeMe Equal | 6.673130 | 5.444441 |
| EMA Pooled 80K | **8.031946** | **6.798355** |

本次 Pooled 在两种协议中均差于 Raw 和 DeMe Equal。P50 DeMe scale=0.5 的既有 FID 为 `5.408983`，但它包含合并缩放选择。所有协议内相关模型的初始噪声 bank 已逐 batch 配对核对（3,125/3,125 哈希一致）。详见 [FID 对照](03_POOLED_FID50K_COMPARISON.md) 与 [科研判断](04_POOLED_VS_DEME_RESEARCH_DECISION.md)。

## 验收文档

- [01_POOLED_TRAINING_CONTRACT.md](01_POOLED_TRAINING_CONTRACT.md)：目标函数、Pooled timestep 抽样、预算匹配和可比性。
- [02_POOLED_80K_TRAINING_EVIDENCE.md](02_POOLED_80K_TRAINING_EVIDENCE.md)：真实训练命令、80K 证据、checkpoint、资源与有效 batch 细节。
- [03_POOLED_FID50K_COMPARISON.md](03_POOLED_FID50K_COMPARISON.md)：P50 / corrected P100 正式结果、配对 bank 和原始 JSON。
- [04_POOLED_VS_DEME_RESEARCH_DECISION.md](04_POOLED_VS_DEME_RESEARCH_DECISION.md)：对共享训练与 DeMe 的结论、边界及科研决策。

## 本轮脚本与运行产物

- 训练：[`../scripts/train_pooled_deme.py`](../scripts/train_pooled_deme.py)、[`../scripts/run_pooled_80k.sh`](../scripts/run_pooled_80k.sh)
- 预检：[`../scripts/preflight_pooled.py`](../scripts/preflight_pooled.py)、[`../scripts/run_preflight_train.sh`](../scripts/run_preflight_train.sh)
- 评价：[`../scripts/evaluate_pooled_50k.py`](../scripts/evaluate_pooled_50k.py)
- 训练配置、命令、哈希、状态、日志和 GPU 快照：[`../runs/pooled80k/`](../runs/pooled80k/)
- P50 评估：[`../runs/evaluations/pooled80k_p50_50000_seed20261024/`](../runs/evaluations/pooled80k_p50_50000_seed20261024/)
- P100 corrected 评估：[`../runs/evaluations/pooled80k_p100_corrected_50000_seed20261024/`](../runs/evaluations/pooled80k_p100_corrected_50000_seed20261024/)
- 预检、短程保存恢复：[`../runs/preflight.json`](../runs/preflight.json)、[`../runs/preflight_train/`](../runs/preflight_train/)、[`../runs/preflight_resume/`](../runs/preflight_resume/)

## 历史对照锚点

- EMA 基座、DeMe Equal 结果：`deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/`
- EMA scale=0.5 与 corrected P100 Raw/Equal：`deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/evaluations/`
- 固定 CIFAR FID reference：`deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz`

## 精简证据包

`P12_evidence_bundle.zip` 包含本目录文档、运行脚本、配置、结果 JSON、噪声哈希和日志，不含大型 Checkpoint 或 100,000 张 PNG。服务器未挂载 Windows `F:\CLASS\...` 目标目录；zip 保存在本验收目录供同步。
