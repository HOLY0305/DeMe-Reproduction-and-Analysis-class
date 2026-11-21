# 算力、资产与资源成本登记

## GPU 使用范围

正式训练和主要生成评估使用获准的 Tesla V100-SXM2-32GB，UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。早期 P05/P06 的 CUDA 可见性曾阻断实验；后来原生 SSH/授权执行上下文提供了 GPU。训练进程耗时、PyTorch 进程峰值和 `nvidia-smi` 整卡共享显存不是同一个指标，下面分开记录。

## 可核验的大型训练

| 阶段 | 训练 | 有效 updates | 进程耗时 | 进程峰值 allocated / reserved | 说明 |
|---|---|---:|---:|---:|---|
| Adapter-only | Google non-EMA，四支各20K | 80,000 | 可见 GNU-time 记录合计至少20,235.28 s（5.62 h） | 不统一 | 合计含B2一次失败尝试；B2另有一份空时间记录，因此项目总耗时不可核验为完整值。该实验只更新Projection。 |
| P10 | Google non-EMA Full DeMe，四支各20K | 80,000 | 33,136.92 s（9.20 h） | 1,908 / 2,080 MiB | 训练报告汇总；process peak。 |
| P10 | VainF EMA Full DeMe，四支各20K | 80,000 | 30,991.34 s（8.61 h） | 1,994 / 2,181 MiB | 四支 `real` 记录求和；process peak。 |
| P12 | VainF EMA Pooled DeMe-objective，单模型80K | 80,000 | 34,089.30 s（9.47 h） | 1,901 / 2,080 MiB | process peak；训练日志。 |
| P13 | VainF EMA L2-SP-DeMe，四支各20K | 80,000 | 38,115.97 s（10.59 h） | 未测得可归属的进程峰值 | 27.5–28.5 GiB 是共享GPU整卡使用量，不归因于该训练进程。 |

P10 Google Full、P10 EMA Full、P12 Pooled、P13 L2-SP 四项大规模训练合计 **136,333.53 s（37.87 GPU-hours）**，仅是这四项有汇总耗时的训练成本，不含 Adapter-only未完整记录成本、MA-BA共同前缀、短程 smoke/preflight、重启等待或所有探索。不得将37.87小时称为整个项目精确总耗时。

MA-BA在线四臂 seed `20261031` 的共同前缀之后，实测 process SM-active 秒为 Equal 5,656.03、Fixed-skew 5,660.27、Local-loss 5,581.45（含740.50秒utility信号）、Merge-aware 5,325.81（含3,907.89秒utility信号）。这四个数合计22,223.56秒（6.17 SM-active小时），但它们不是完整项目耗时：共同12K前缀不在其中，而且该数字包含采样型信号，不是纯优化器训练时间。seed `20261032` 部分运行到5,064 updates后停止，wall 1,475秒、SM-active 892.76秒，没有FID。

## 可核验的评价成本

`data/training_costs.csv` 逐FID事件保留 JSON 中的生成时间、FID时间、样本数、可用进程CUDA峰值和整卡快照。当前结构化结果中有生成时间字段的事件合计 **205,929.85 s（57.20小时）**，FID时间字段合计 **3,153.83 s（0.88小时）**。其中有生成耗时的50K事件为17条、共127,734.29 s（35.48小时）；5K/4,992事件为103条、共78,195.56 s（21.72小时）。另有缺耗时字段的50K/256样本结果；不根据FIDs数量外推缺失耗时。P8 EMA Raw P50的嵌套时间记录已计入。这些合计只覆盖JSON中明确写出的时间，不是整个项目全部采样成本。

| 评价范围 | 事件数/样本量 | 可记录耗时 | 限制 |
|---|---:|---:|---|
| 正式FID-50K | 27条事件 | 17条有生成耗时字段；16条有FID耗时字段 | 其余耗时缺失；P5两个horizon FID只存于汇总对象，无耗时字段。有些历史评估记录缺脚本哈希或模型SHA，原样留空。 |
| 5K / 4,992探索 | 103条 | 103条有生成耗时字段，11条有FID耗时字段 | 不等价于50K质量评价；候选筛选导致选择偏差。 |
| 256张方向探针 | 3条 | probe JSON记录 | 高方差，不与50K绝对FID对照。 |

P11总索引报告新增采样约10.47 GPU-hours；P13三项新增50K生成约24,012.39秒（6.67小时），FID约987.46秒（16.46分钟）。逐run数据优先以结果JSON和CSV为准。

## 模型、数据与脚本资产

- `data/model_checkpoint_registry.json`：122个记录条目，涵盖Google non-EMA、VainF EMA源与转换基座、CIFAR数据/reference、P10各分支、P12、P13和已评估merge模型。条目不是122个独立训练模型；原模型文件不复制进归档。
- `data/source_code_registry.csv`：本项目修改/运行脚本的归档路径、原始路径、文件大小和SHA256。
- `data/artifact_evidence_registry.csv`：轻量原始JSON、配置、命令、状态、诊断和报告副本的登记。
- `data/project_manifest.json`：事件计数、代码/证据文件数和历史记录缺口。

主要固定身份：

| 资产 | SHA256 / 身份 | 原始位置 |
|---|---|---|
| Google Hub non-EMA `.bin` | `ac3416a548879738893e935b42cab9119f51745b62bec4b6d8375e4d86e98ea4` | `deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/` |
| VainF EMA源权重 | `6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3` | `deliverables/DEME_EMA_PROTOCOL_STUDY_20261106/验收/assets/source/` |
| VainF EMA本地转换基座 | `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9` | `deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/` |
| CIFAR train source parquet | `8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883` | `deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/` |
| FID reference | `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043` | `.../evaluation/reference/cifar10_train_pytorch_fid_v030.npz` |

完整Checkpoint、原始样本PNG、缓存和环境体积大，保留在原实验目录，不包含于Master Archive ZIP。精确路径与现有SHA只在资产清单有证据时填写；缺项为null，不由目录名推断。
