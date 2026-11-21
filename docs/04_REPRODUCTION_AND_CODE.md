# 源码、环境、复现与工程边界

## 代码事实与路径

1. 官方仓库固定 commit：`MqLeet/DeMe@13d74a81b73706ec1dfea8c0ad08f395acba24f3`。代码在 `vendor/deme_official_pinned/`，与 `vendor/deme_local_patched/` **两个版本分开**，不能误将本地补丁写成官方原实现。
2. 完整 CIFAR Full DeMe 真实训练源码快照：`src/train/full_deme_train.py`、`src/actual_training_overlay/train_unconditional_deme_full.py`；两者出处不同，需核对历史命令实际选择的版本。
3. EMA 基座转换：`src/data/convert_ema_base.py`。CIFAR-10 ImageFolder：`src/data/prepare_cifar10.py`。
4. 模型与合并：`src/model/official_patched_unet_2d.py`、`src/merge/`；identity-initialized 9 Projection，完整 Student 36,237,827 参数。
5. 评价：`src/evaluation/` 包含原始 P50/P100 参考脚本；P15 `src/methods/minsnr_p15/` 包含正式 P100 corrected wrapper 和 Min-SNR P50 runner。
6. 训练扩展：src/methods 内现有 Pooled、L2-SP、Min-SNR、MA-BA、P17/P18/P19 专家蒸馏与诊断的真实历史运行源码。实际命令、版本和结果映射见 docs/reproducibility/V2/REPRO_RUNBOOK.md，完整模型权重尚未下载。

## 已知核心配置

- 数据：CIFAR-10 train，RGB 32×32，[-1,1]；固定 1000-step linear beta (1e-4→0.02)，epsilon prediction。
- 专家：B0 [0,250)、B1 [250,500)、B2 [500,750)、B3 [750,1000)，每支20K optimizer updates。
- 方法：local/global timestep 混采，p_global=0.4，冻结基座 Teacher consistency，完整 U-Net + 9 Projection。
- 训练：FP32、AdamW、micro16×accum4、EMA。更详细的 LR/warmup/seed以 `provenance/P14_master_snapshot/05_TRAINING_AND_SAMPLING_PROTOCOLS.md` 为准。
- 评估：CIFAR-10 train 50K FID reference SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`，pytorch-fid 0.3.0，固定初始 noise bank（50K，3125×16）。
- P100 legacy 的先前时间步处理存在错位；corrected P100 必须单列。
- 目前此 Windows workspace **不包含**所有模型 checkpoint、50K PNG 和可直接在 Windows GPU 上运行的对应 Linux 环境。运行命令保留在原 P14 `evidence/`、`source_code_registry.csv` 及后续验收报告内。不要在未测试前编造一键训练命令。

## 开发和维护原则

- 保持 `vendor/` 只读作为溯源基准；新方法代码不要直接修改 vendor 文件。
- 真实实验脚本保留独立来源，不悄悄将 P17 与 P19 的设置合并成单个“最优”虚构实现。
- 按 `audit/curated_file_registry.csv` 的 SHA256 引用快照；后续改动新建明确版本并保留 diff。
- 本目录的 `data/summary/` 是分析派生物，真实评价结果应链接对应原始 JSON/报告。
- 不得将仅 GPU smoke 的 checkpoint 误认为 P10 四专家正式 checkpoint。
- 本机 Work 制作报告时通过其自身的文件/目录访问途径读取 workspace；无需也不应强制 Work 使用聊天专用 Remote Desktop Commander 插件。


## 2026-11-21 V2 增量说明
MA-BA、P18、P19 真实源码与实验结果、P20 五点结果已补齐到 workspace，112 张正式同噪声样例位于 assets/paired_samples。P0–P4 部分历史记录、MA-BA seed20261032 以及完整权重仍保留缺口。以 docs/08_FINAL_RESEARCH_STATUS.md 为最新状态。
