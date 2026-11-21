# DeMe 复现运行交接（历史路径说明，不在本轮执行）

本说明对应已经发生的历史命令；本轮没有训练、推理采样或 FID 调用。服务器真实路径以 Linux `/raid/huanghonglin/workspace/Generative` 为根。

## 执行链

1. **公开基座与环境**：Google `google/ddpm-cifar10-32` 固定 revision/文件哈希见 `DEME_REAL_EXPERIMENT_20261022/assets/model/model_manifest.json`。VainF EMA translated base 在 `DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/`，哈希见 P11/P18 身份记录。patched Diffusers 与官方脚本差异应以 P05/P06/P14 中的本地锁定快照为准；P14 server source registry 和本地 SHA 记录在 `P14_SOURCE_REGISTRY_LOCAL_CHECK.csv`。
2. **数据准备**：CIFAR-10 ImageFolder 由 `DEME_REAL_EXPERIMENT_20261022/scripts/prepare_cifar10_imagefolder.py` 处理；分布/文件清单在对应 `dataset_manifest.json`。训练依赖 ImageFolder 与本地模型快照。CIFAR-10 训练图片未复制到 DELTA。
3. **四专家 Full DeMe**：Google Full DeMe 历史入口 `DEME_REPRO_ALIGNMENT_20261028/scripts/run_full_finetune_baseline.sh`，训练器 `train_unconditional_deme_full.py`，四支命令、配置、源 SHA 与结果在 `runs/formal_full_finetune_20261028/`。VainF EMA 入口/训练器在 `DEME_BASE_SENSITIVITY_20261108/`，四专家各 20K；执行记录见 `runs/ema_full_finetune_baseline/`。需要 CUDA GPU。
4. **Task Vector 合并**：真实 P10/P11 合并器来自 P14 核心源注册；本地副本 SHA `1d8b91e…fc4eae7`，P11 sampler SHA `a314e540…50d8d545`。P11、P13、P15 merge registry 给出 base + expert branch + merge formula、合并模型哈希。不要将不同 base、不同分支来源混合。
5. **P50 FID**：固定历史协议为 leading 50-step DDIM、50,000 样本、seed rule 20261024、CIFAR-10 train 50K reference、`pytorch-fid==0.3.0`、InceptionV3 pool3/2048D。reference SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。原始 JSON 与 `noise_bank_hashes.json` 记录模型身份、采样器和逐 batch pairing。P20 五点完整数值已在用户本地包中，不在这里重复。
6. **后期诊断与 KD**：P16 gate 记录为 FAIL；P17 的退化结果由 P18 只读诊断；P19 的独立稳定 A/B 各 2,000 updates、EMA FID 证据与 finalization-only 修复记录均是历史归档。P18/P19 当前 delta 包含其必要代码闭包和机器数据。

## 可复现边界

这份文档不是新的启动脚本。离线完整重跑仍需取得索引列出的权重、原 CIFAR 数据、按固定 SHA 的 patched 环境和 CUDA 设备。真实历史命令来自各 run 目录的 `command.txt`/shell launcher；不得把本说明改写成“本次运行命令”。
