# DeMe 实验进度

更新时间：2026-10-22 20:57 HKT（正式 Baseline branch 0 运行中）

## 已完成的真实实验

- 在用户指定的 Tesla V100-SXM2-32GB（GPU-a413347d-e341-ea31-7b08-2edac0221c5b）上通过 0.68 秒单卡 CUDA probe。
- 固定 DeMe branch 0 [0,250) 完成 5 次有效更新；另外三个 timestep 分支各完成 5 次。总计 20 次短更新，全部 9/9 可训练 adapter 张量首步变化。每个分支的 checkpoint 均保存，大小 145,081,551 bytes。
- 调用保留源码中的 TaskVector.learn_addition 做等权合并，逐参数核对公式最大绝对误差 2.3842e-7。通过 50-step DDIM 生成 16 张 32×32 RGB 图像并保存网格。
- 为估算正式配置，在同一获准卡完成一次 batch=64 单步校准。无 OOM，loss=0.09333，PyTorch 峰值 allocated/reserved 为 3.85/4.34 GiB，生成单步 checkpoint。该值是容量校准，不是 Baseline 结果。

主要结构化结果：branch 0 [smoke_result.json](../runs/smoke_attempt_01/smoke_result.json)、branch 1 [branch_result.json](../runs/branches/branch_01-attempt_01/branch_result.json)、branch 2 [branch_result.json](../runs/branches/branch_02-attempt_01/branch_result.json)、branch 3 [branch_result.json](../runs/branches/branch_03-attempt_01/branch_result.json)、合并与采样 [merge_result.json](../runs/deme_merge_short_attempt_01/output/merge_result.json)、batch=64 校准 [calibration_result.json](../runs/baseline_batch64_calibration_01/calibration_result.json)。样本网格：[samples_grid.png](../runs/deme_merge_short_attempt_01/output/samples_grid.png)。

## 正式 Baseline 运行中

- 2026-10-22 19:28 HKT 启动 `runs/formal_baseline_20261022/run_sequence.sh`，只使用获准 GPU UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。复用固定 DeMe trainer、P05/P06 补丁、现有 CIFAR-10 与 pinned `google/ddpm-cifar10-32` 资产；源码文件不变，训练日志 overlay SHA256 见 `runs/formal_baseline_20261022/runtime_overlay_manifest.json`。
- 配置按论文 CIFAR-10：四支分别为 `[0,250)`、`[250,500)`、`[500,750)`、`[750,1000)`；每支目标 20,000 次有效 optimizer update、batch 64、LR `2e-4`、`p=0.4`、EMA 与 channel-wise adapters，checkpoint 每 1,000 次保存。命令行 `--smoke_test` 仅跳过中途图像预览，不改变更新目标。
- Branch 0 于 2026-10-22 21:06:27 HKT 完成 20,000/20,000 更新，耗时 1:37:48，20,000 条 loss 全有限：均值 0.065150、中位数 0.081481、范围 0.009142–0.133095、末 100 步均值 0.068713，KD loss 均值 0.000259。PyTorch CUDA peak allocated/reserved 为 4,287,144,960 / 4,752,146,432 bytes。最终 EMA adapter 权重 SHA256 为 `32fce2e96e2cad0c523caef14490eaf54c3a88d49c076ece2563887ff12bc642`，结果与日志见 `runs/formal_baseline_20261022/branch_00/`。
- Branch 1 `[250,500)` 于 2026-10-22 22:42:17 HKT 完成 20,000/20,000 更新，实际 wall time 1:35:10，loss 全有限：均值 0.020638、中位数 0.016833、范围 0.010845–0.058108、末 100 步均值 0.020032，KD loss 均值 0.000122。PyTorch CUDA peak allocated/reserved 为 4,287,177,728 / 4,752,146,432 bytes。最终 EMA adapter 权重 SHA256 为 `3f302cf77256b110cb5b7d2d6df42ef7278102416241f023970291e941834a2c`，日志与 checkpoint 见 `runs/formal_baseline_20261022/branch_01/`。
- Branch 2 `[500,750)` 于 22:42:17 HKT 自动启动；截至 22:58 HKT 已完成 3,457/20,000 更新、逐步 loss 全有限，`checkpoint-3000` 已保存。启动前获准卡空闲 4,955 MiB；训练序列 PID 1049654 与评估 watcher PID 1098498 仍运行，Branch 2 使用相同获准 GPU UUID。Branch 0/1 平均实测速度约 3.45 updates/s，80K 更新粗估约 6 小时 26 分钟，不含合并搜索与 50K FID；共享负载会改变实际时间，该估算不作为暂停条件。每支开始前脚本检查获准卡显存；CUDA OOM 时从本支最新 checkpoint 恢复并等待资源，不会终止其他进程或切换 GPU。
- 论文附录确认 CIFAR-10 设置为 N=4、p=0.4、每支 20K iterations、batch64、LR 2e-4；合并采用 FID 驱动的变步长网格搜索，每个候选生成 5K 张，最终报告 50K FID。执行配置与已核实论文设置一致。
- FID Inception 权重已完整缓存在 `runs/formal_baseline_20261022/torch_cache/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth`（95,628,359 bytes；SHA256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`），并已成功在 CPU 上加载。环境锁文件中的 `pytorch-fid==0.3.0`、`scipy==1.13.1` 已按锁版本补装。
- 正式 FID 尚未产生。四支完成后，评估脚本会通过固定 DeMe `learn_addition` 完成合并、候选系数搜索、DDIM 50 生成和独立 seed 的 50K FID；论文没有公开 CIFAR 的具体系数网格，结果会注明本地搜索方案。

## 数据、模型和固定源码

- CIFAR-10 train 来自 UofT CS Hub 固定 revision 0b2714987fa478483af9968de7c934580d0bb9a2，导出 50,000 张 32×32 RGB、每类 5,000 张；原 Parquet SHA256 与 Hub LFS 一致。数据 license 字段仍为 unknown。
- google/ddpm-cifar10-32 固定 revision 267b167dc01f0e4e61923ea244e8b988f84deb80，模型卡为 Apache-2.0。
- DeMe 固定源码 commit 13d74a81b73706ec1dfea8c0ad08f395acba24f3，P05/P06 补丁、trainer、merge、task_vectors 均保留。运行时只用单次日志 overlay，未改固定训练源码。

## 资源与结果边界

- 四个 batch=1 短分支各 5 更新耗时分别为 87.33、69.04、69.55、71.62 秒；每支 PyTorch 峰值 allocated/reserved 为 620/754 MiB。一次 batch=64 容量校准单步 loss=0.093327，峰值 allocated/reserved 为 3.85/4.34 GiB；两者均不是质量结果。
- 正式 Branch 0 完成 20K 更新，用时 1:37:48，PyTorch CUDA peak allocated/reserved 为 4,287,144,960 / 4,752,146,432 bytes。基于首支的 4×20K 粗略训练估算为约 6:31，最终以四支实际日志为准。
- 16 张 50-step DDIM 图像和等权合并仅用于机制检查。正式分支尚未全部结束，合并、正式采样和 FID/KID 仍未完成；不能据当前 loss 宣称生成质量或复现论文 FID。

## 错误、修复与警告

1. Toronto 原始 CIFAR 下载太慢，未完成的约 24 MB 下载已移除；切换到固定 UofT CS Hub revision 并校验 Parquet SHA256。
2. Smoke 脚本初版检查错误的 dataset manifest 路径，已修正。
3. 一次 overlay 参数检查未设置固定 patched-source PYTHONPATH；补上后通过，固定源码无需修改。
4. 早先一次合并 CPU 断言仅报裸 AssertionError；拆分核查后，数据集、Pipeline 与 identity adapter 分别通过，未复现问题。
5. 训练日志提示 Linux kernel 5.4 低于推荐 5.5；本轮训练均完成，没有因该警告挂起。未做驱动调查或系统改动。

## 科研判断与下一步

四分支更新、TaskVector 合并与推理机制已通过短程核验。正式最小 Baseline 已按 N=4、每支 20K updates、batch=64、LR=2e-4、p=0.4 配置启动；每支完成后自动进入下一支。先前基于一次 batch64 校准的 42.2 小时点估计将由正式日志实测替换。

MA-BA 保持 MEDIUM / PROCEED WITH CAUTION。可证伪主假设：在完整计入校准和合并搜索开销的相同 GPU 秒数下，按 merged-model marginal utility 分配 DeMe specialist 更新，是否优于原始等分和 local-loss 控制的独立 CIFAR-10 FID。5-step 结果不支持或反驳该质量假设。

下一项直接实验：保持正式训练序列运行至四个 20K 分支 checkpoint 完成；再依照已记录的系数候选计划调用固定 DeMe 合并函数，生成 5K/候选搜索样本与独立种子的 50K FID 样本。正式 Baseline 之后再启动 MA-BA 对照。
