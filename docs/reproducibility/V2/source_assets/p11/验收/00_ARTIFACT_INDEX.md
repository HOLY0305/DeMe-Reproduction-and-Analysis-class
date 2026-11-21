# DeMe-P11 产物索引

本目录汇总 EMA 基座 DeMe 收益诊断。正式报告在其余四个 Markdown 文件；大型模型和 PNG 保留于 P10/P11 Linux 原运行目录。

## 当前执行状态

- P50 scale `0.5` 的正式 50K 确认完成：FID `5.408983`；与历史 EMA Raw/Equal 的初始噪声 bank 全匹配。
- P100 corrected 的 Raw/Equal 配对 50K 已完成。
- P100 legacy scale `0.75` 的预注册 50K 确认完成：FID `4.264826`；与历史 EMA Raw/Equal 的初始噪声 bank 全匹配。
- held-out 分段 noise-prediction MSE 已完成：512 张 test images，每个 timestep 区间 128 张；专家误差差异很小。
- 本轮未训练模型；所有 GPU 任务仅使用授权 V100 UUID。
- P11 新增 15 次生成评价（11 组 4,992 张探索、4 组 50K 确认）：累计生成耗时约 `10.47 GPU-hours`，FID 特征/计算约 `16.6 min`；另有 held-out MSE 单次约 14 秒。各任务 JSON 记录 GPU、噪声 hash、样本数和峰值显存。

## 本轮报告

- [01_EMA_MERGE_SCALE_DIAGNOSIS.md](01_EMA_MERGE_SCALE_DIAGNOSIS.md)：EMA 四专家 Task Vector 全局缩放对照，含 4,992 张配对探索及按预设规则选择的确认结果。
- [02_P100_SAMPLER_CONSISTENCY.md](02_P100_SAMPLER_CONSISTENCY.md)：P100 legacy 的 9 个 transition 错位、corrected 实现及同噪声生成对照。
- [03_TASK_VECTOR_AND_TIMESTEP_DIAGNOSIS.md](03_TASK_VECTOR_AND_TIMESTEP_DIAGNOSIS.md)：Task Vector 幅度、相似度和 held-out timestep 噪声预测 MSE。
- [04_RESEARCH_DECISION_AND_NEXT_TRAINING.md](04_RESEARCH_DECISION_AND_NEXT_TRAINING.md)：事实、机制解释边界与下一项最小科研决策。

## 主要执行代码与配置

- `../scripts/prepare_p11_merges.py`：从各自共同基座构造四种预设 EMA 合并强度及数值不变量。
- `../scripts/run_p11_sampling.py`：固定噪声 bank 采样、FID、legacy/corrected P100 及小批数值 probe。
- `../scripts/run_p11_scale_exploration.sh`：P50、P100 legacy 的八格预注册强度扫描入口。
- `../scripts/run_p11_corrected_p100.sh`：corrected P100 Raw/Equal/候选的配对探索入口。
- `../scripts/run_p11_corrected_p100_50k.sh`：corrected P100 Raw/Equal 成对 50K 确认入口。
- `../scripts/run_p11_scale_confirmations.sh`：只运行预注册选出的 P50 scale 0.5 与 P100 legacy scale 0.75 各一组 50K。
- `../scripts/analyze_p11_task_vectors.py`：CPU Task Vector 范数、分层范数和 cosine 分析。
- `../scripts/run_p11_noise_prediction_mse.py`：固定 CIFAR-10 test 图像、timestep、noise 的分段去噪 MSE。
- `../evidence/p11_preregistered_protocol.json`：采样前锁定的候选、确认门槛、噪声 bank 和授权 GPU。
- `../evidence/scale_exploration_summary.json`：四档 scale 的两个协议配对探索、规则计算与预注册选择结果。
- `../evidence/p100_corrected_50k_matched_summary.json`：corrected P100 Raw/Equal 50K FID、noise bank 全匹配与相对效果变化。
- `../evidence/p100_corrected_50k_noise_bank_match.json`：corrected Raw 与 P9/P10 历史协议的 3,125/3,125 noise hash 和 reference 核对。
- `../evidence/scale_confirm_p50_noise_bank_match.json`：P50 scale `.5` 与 EMA Raw、Equal 的逐 batch noise hash 与 reference 核对。
- `../evidence/scale_confirm_p100_legacy_noise_bank_match.json`：P100 legacy scale `.75` 与 EMA Raw、Equal 的逐 batch noise hash 与 reference 核对。
- `../evidence/historical_anchors/SOURCE_MANIFEST.json`：随本轮证据保留的 P8 Raw、P9 Raw P100、P10 EMA Equal 结果和 P10 噪声哈希文件的原路径及 SHA256。

### 实际执行入口

从工作根目录运行，以下入口对应本轮已完成的工作：

```bash
bash deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_scale_exploration.sh
bash deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_corrected_p100.sh
bash deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_corrected_p100_50k.sh
bash deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_scale_confirmations.sh
P06_20261020_01/env/bin/python -u deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_noise_prediction_mse.py --ema-scale 0.5
```

## 关键真实产物

- `../runs/merge_models/merge_registry.json`：EMA base/专家哈希、scale 0/0.5/0.75/1.0 的合并权重、输出模型哈希及等式检查。
- `../runs/sampler_probe.json`：固定噪声下 legacy 与 corrected P100 数值对照及 scale=0 等价性检查。
- `../runs/task_vector_diagnostics.json`：EMA/non-EMA Task Vector 的机器可读分析。
- `../runs/heldout_noise_prediction_mse.json`：分段 MSE、图像清单、随机噪声与模型哈希。
- `../runs/scale_exploration_sequence.log`：P50/P100 legacy 预设强度扫描原始日志。
- `../runs/scale_confirmation_50k.log`：P50 `.5` 与 P100 legacy `.75` 两个 50K 确认日志。
- `../runs/corrected_p100_confirmation_50k.log`：corrected P100 Raw/Equal 50K 对照日志。
- `../runs/evaluations/<task>/result.json`：每个样本数、FID、权重与代码哈希、timestep、噪声哈希索引、GPU、耗时和峰值显存。
- `../runs/evaluations/<task>/noise_bank_hashes.json`：逐 batch 初始噪声 SHA256。
- `../runs/evaluations/<task>/samples/`：原始图像，仅留在 Linux 运行目录。

## 历史对照来源

- P10 EMA 四分支训练及 Equal 评估：`../../DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/`
- P10 EMA 转换基座：`../../DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/`
- P9 冻结 P100 公开实现：`../../DEME_EMA_100STEP_REPRO_20261108/验收/scripts/run_public_ema_ddim100.py`
- FID reference：`../../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/reference/cifar10_train_pytorch_fid_v030.npz`

P11 的探索 bank 使用 seed `20261109`，与 P10 历史 50K bank 的 seed `20261024` 分离。历史结果和本轮结果按各自真实样本数解释，不把 5K 与 50K FID 当作同精度估计。

Windows 目标盘未挂载时，可使用本验收目录中的精简证据包 `P11_evidence_bundle.zip`；包内不包含大型 Checkpoint 或 PNG。
