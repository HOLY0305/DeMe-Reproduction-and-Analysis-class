# DeMe 扩散模型复现与分析

本仓库整理 DeMe 的 P0–P20 历史实验、E1 专家更新几何诊断与 E3 性能—搜索成本对照材料。项目不包含模型权重、优化器状态、完整 50K 生成图像缓存或 CIFAR-10 原始数据。

## 当前论文与研究结论

- **公开匿名论文包**：[`reports/paper/final_submission_public/00_ARTIFACT_INDEX.md`](reports/paper/final_submission_public/00_ARTIFACT_INDEX.md)，含中文论文、28 页 PDF、LaTeX 分章源、参考文献、图件和绘图数据。姓名、学号及其他个人提交信息仅保留在本地个人版本。
- **冻结研究叙事**：[`docs/01_research_narrative/FINAL_NARRATIVE_v1.0.md`](docs/01_research_narrative/FINAL_NARRATIVE_v1.0.md)。
- **最终证据与结果**：[`docs/09_FINAL_EVIDENCE_AND_RESULTS.md`](docs/09_FINAL_EVIDENCE_AND_RESULTS.md)。
- **研究共识与限制**：[`docs/10_FINAL_CONSENSUS_AND_LIMITATIONS.md`](docs/10_FINAL_CONSENSUS_AND_LIMITATIONS.md)。
- **论文修订交接**：[`docs/11_PAPER_REVISION_HANDOFF.md`](docs/11_PAPER_REVISION_HANDOFF.md)。
- **E1/E3 完整证据包**：[`evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/00_ARTIFACT_INDEX.md`](evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/00_ARTIFACT_INDEX.md)。
- **E3 逐候选 CSV**：[`data/summary/e3_scale_search_results_20261126.csv`](data/summary/e3_scale_search_results_20261126.csv)。
- **E3 性能—成本图**：[`reports/figures/fid_vs_search_cost_e3.svg`](reports/figures/fid_vs_search_cost_e3.svg)。

核心结果：固定四个 VainF EMA 时间步专家和 P50 五点尺度网格中，s=0.5 的确认 FID 为 5.4089827665，Equal s=1 为 6.6731304057；corrected P100 中直接迁移该尺度后，FID 为 4.4886572043，Equal 为 5.4444408311。Gram 第一主方向占四专家总更新能量 50.38%，平均任务向量与该方向的余弦相似度为 0.99643677。嵌套候选比较中，五点尺度校准与受限 17 点搜索的 FID 分别为 5.4089827665 和 5.2701701240；逻辑探索图像量分别为 24,960 和 84,864。该候选空间不是完整连续权重搜索，运行时间记录不用于声称标准化加速倍数。

## 复现指南

### 任务、主论文与源码

本项目研究 CIFAR-10 无条件图像生成，复现 DeMe 的时间步专家微调与任务向量合并，并检验训练目标与合并系数对 FID 的影响。主论文为 Qianli Ma 等人的 *Decouple-Then-Merge: Finetune Diffusion Models as Multi-Task Learning*，发表于 CVPR 2025。[论文](https://openaccess.thecvf.com/content/CVPR2025/html/Ma_Decouple-Then-Merge_Finetune_Diffusion_Models_as_Multi-Task_Learning_CVPR_2025_paper.html)

上游版本固定为 [MqLeet/DeMe @ 13d74a81b737](https://github.com/MqLeet/DeMe/tree/13d74a81b73706ec1dfea8c0ad08f395acba24f3)。上游快照说明和本地 P06 补丁分别见 [vendor/deme_official_pinned](vendor/deme_official_pinned/) 与 [vendor/deme_local_patched](vendor/deme_local_patched/)。正式运行的脚本身份见[源代码登记](provenance/P14_master_snapshot/data/source_code_registry.csv)。

### 本组改动

- **P13 L2-SP**。在原 DeMe 目标中加入学生参数到初始化基座的平方距离惩罚，系数为 `1e-6`。
- **P15 Min-SNR-5**。使用 `min(1, 5/SNR(t))` 重加权逐样本噪声预测损失，保持教师一致性项。P13 和 P15 均训练四支专家，同尺度 P50 FID 均高于基准 DeMe。 [P13 结果](docs/experiments/05_l2sp/P13_fid.md) · [P15 结果](docs/experiments/06_minsnr/P15_fid.md)
- **训练后分层评价**。先固定专家等权方向检验五点尺度，再在 `s=0.5` 以固定系数总量考察 12 个有向权重转移。用 4,992 张共同噪声样本筛选并以 50,000 张确认。[逐候选数据](data/summary/e3_scale_search_results_20261126.csv)

### 环境安装与数据准备

在具备 CUDA 的 Linux 主机上，从仓库根目录执行以下安装与数据准备命令。正式环境记录为 Python 3.9.25、PyTorch 2.0.0+cu118、TorchVision 0.15.1+cu118、CUDA 11.8、补丁版 Diffusers 0.15.0.dev0 和 pytorch-fid 0.3.0。环境文件用于安装依赖，历史 Python 补丁版本见[环境记录](docs/reproducibility/V2/source_assets/p16/验收/01_ASSET_IDENTITY_AND_FORWARD_AUDIT.md)。

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu118 \
  conda env create -f vendor/deme_local_patched/environment.yml
conda activate deme
python -m pip install pytorch-fid==0.3.0
export PYTHONPATH="$PWD/vendor/deme_local_patched${PYTHONPATH:+:$PYTHONPATH}"
python src/data/prepare_cifar10.py
```

数据脚本固定 `uoft-cs/cifar10` revision `0b2714987fa478483af9968de7c934580d0bb9a2`，将 50,000 张训练图像导出到 `src/assets/cifar10/cifar10_imagefolder_train`。训练使用 32×32 RGB 并归一化到 [-1, 1]。训练前按[复现手册](docs/reproducibility/V2/REPRO_RUNBOOK.md)准备对应模型基座及历史评测资产。P10、P13、P15 的同尺度主比较使用转换后的 VainF Diff-Pruning v0.0.1 EMA 基座，转换入口为 [convert_ema_base.py](src/data/convert_ema_base.py)。Google non-EMA 对照使用 `google/ddpm-cifar10-32` revision `267b167dc01f0e4e61923ea244e8b988f84deb80`。

### 基线与改进版训练命令

下列入口对应已归档的历史 Linux 运行。启动脚本引用原主机的数据、基座、GPU 和输出路径，迁移时需按复现手册映射到本机实际位置。正式命令和每支参数可查 [P10](provenance/P14_master_snapshot/evidence/run_records/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/) · [P13](provenance/P14_master_snapshot/evidence/run_records/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/) · [P15](evidence/source_p15/minsnr/branches/)。

```bash
# P10 基线，VainF EMA Full DeMe
bash src/train/ema_full_deme_launch.sh

# P13，L2-SP
bash src/methods/l2sp/l2sp_launch.sh

# P15，Min-SNR-5
bash src/methods/minsnr_p15/run_minsnr5_deme.sh
```

三种配置均从同一 EMA 基座独立初始化四支专家，区间为 [0,250)、[250,500)、[500,750)、[750,1000)。每支 20,000 次有效更新，训练种子 `20261028`。训练采用 FP32、全 U-Net 加 9 个通道投影、冻结教师和模型 EMA。AdamW 的 β 为 (0.95, 0.999)，weight decay 为 `1e-6`，epsilon 为 `1e-8`，学习率 `2e-4`，预热 500 次后余弦衰减。microbatch 为 16，梯度累积 4 步，完整累积批量为 64。每个 microbatch 以 0.6/0.4 概率从专家局部区间或全局时间步采样，使用 1,000 步线性 beta 日程与 epsilon prediction。[协议详情](provenance/P14_master_snapshot/05_TRAINING_AND_SAMPLING_PROTOCOLS.md)

### 生成与评测命令

下列封装依赖对应历史目录中的转换基座、四专家或合并权重、已缓存的 Inception 权重和固定 FID 参考统计。P11 封装包含 P50 主对照与历史 P100 legacy 确认。P100 corrected 通过独立入口运行，结果按协议分别记录。P15 两个合并端点的历史命令可见 [Equal](evidence/source_p15/minsnr/p50/B1_equal/command.txt) 和 [尺度 0.5](evidence/source_p15/minsnr/p50/B2_scale05/command.txt)。

```bash
# P11 合并权重准备及候选确认
python src/merge/p11_runtime/scripts/prepare_p11_merges.py
bash src/merge/p11_runtime/scripts/run_p11_scale_confirmations.sh
bash src/merge/p11_runtime/scripts/run_p11_corrected_p100_50k.sh

# P13 合并权重准备及生成与 FID
python src/methods/l2sp/l2sp_merge.py
bash src/methods/l2sp/p13_runtime/scripts/run_l2sp_evaluation_sequence.sh

# P15 合并权重准备及 P50 生成与 FID
python src/methods/minsnr_p15/prepare_minsnr5_merges.py
python src/methods/minsnr_p15/run_p15_minsnr5_p50.py --scale 1.0 --count 50000 --seed 20261024
python src/methods/minsnr_p15/run_p15_minsnr5_p50.py --scale 0.5 --count 50000 --seed 20261024

# 对已有生成 PNG 独立计算 FID，变量指向准备好的目录和固定参考文件
python -m pytorch_fid --device cuda:0 --batch-size 32 --dims 2048 "$SAMPLE_DIR" "$FID_REFERENCE_NPZ"
```

正式 P50 为 leading 50 步 DDIM（eta=0），每批 16 张，确认种子为 `20261024 + batch_index`。E3 探索使用种子 `20261109` 和 4,992 张样本。主结果采用固定 CIFAR-10 train 50K 参考统计、InceptionV3 pool3 的 2,048 维特征。可从导出的真实图像用 `python -m pytorch_fid --save-stats --device cuda:0 --dims 2048 "$REAL_IMAGE_DIR" "$FID_REFERENCE_NPZ"` 建立自有参考统计，历史数值对比使用原登记的固定参考文件。

### 硬件、训练时间及可用资产

正式训练使用 NVIDIA Tesla V100-SXM2-32GB。下表为每个配置四支训练进程的耗时之和。

| 运行 | 有效更新 | 训练耗时 |
|---|---:|---:|
| P10 Google non-EMA Full DeMe | 4 × 20,000 | 33,136.92 秒（9.20 小时） |
| P10 VainF EMA Full DeMe | 4 × 20,000 | 30,991.34 秒（8.61 小时） |
| P13 L2-SP | 4 × 20,000 | 38,115.97 秒（10.59 小时） |
| P15 Min-SNR-5 | 4 × 20,000 | 31,746.45 秒（8.82 小时） |

耗时依据[历史算力记录](provenance/P14_master_snapshot/10_COMPUTE_COST_AND_ASSET_REGISTRY.md)和 [P15 训练日志汇总](docs/experiments/06_minsnr/P15_training.md)。公开仓库提供源码、配置、历史命令、结果与部分样本。完整运行仍需取得相应基座、checkpoint、参考统计及原始训练数据。

## 目录导航

- `src/`：训练、模型、合并、采样和评价实现。
- `configs/`：实验配置。
- `data/`：结果表与阶段数据。
- `docs/`：实验、研究叙事和复现文档。
- `evidence/`：E1/E3 验收证据。
- `assets/paired_samples/`：配对样本图像及清单。
- `provenance/`：来源与历史快照索引。
- `reports/`：图表与公开论文包。
- `vendor/`：上游代码来源说明；不重复分发上游源码快照。

## 数据与复现边界

结果按基座、训练配置和采样协议分别保存。P50 leading DDIM、P100 legacy 与 corrected P100 不混合。FID-4992 用于候选筛选，FID-50K 用于赢家确认。完整 checkpoint、50K 生成图像和本地机器运行日志不在公开仓库内；可用复现材料和证据边界见 `docs/reproducibility/V2/` 及论文包的索引。
