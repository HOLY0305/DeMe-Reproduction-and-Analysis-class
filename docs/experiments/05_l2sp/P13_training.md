# P13 L2-SP-DeMe 训练证据

## 预检

B0 预检用固定 λ=1e-6 先训练 100 updates、保存 checkpoint，再恢复到 200 updates；不生成 FID。结果为 `PREFLIGHT_COMPLETE updates=200`。初始 Student 与锚定参考距离为 0；恢复后距离和锚定项为正且各损失、梯度有限。200 步时 noise loss `0.02236172`、anchor loss `5.2556e-6`、anchor gradient L2 `3.2421e-6`，anchor/noise 比约 `2.35e-4`。细节见 [preflight JSON](../runs/preflight_b0/preflight_result.json) 及两阶段日志。

## 正式训练契约

- 基座：P10 VainF EMA；权重 SHA256 `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`。
- 四支 `[0,250)`、`[250,500)`、`[500,750)`、`[750,1000)`，各 20,000 个有效 optimizer updates。
- 每支以同一 EMA 基座重新初始化，seed `20261028`；有效 batch 名义配置 16×4，FP32，AdamW，LR `2e-4`，cosine/warmup 500，EMA 开启。
- 唯一训练改动是全 Student（U-Net 与 9 个 identity-initialized Projection）上的未归一化 L2-SP，`0.5 × 1e-6 × Σ(θ−θ₀)²`。参考参数为该分支训练开始时的实际 Student 参数；Teacher、EMA shadow、optimizer state 不在锚定范围。
- 许可 GPU UUID：`GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。脚本只在各分支启动前检查至少 4,000 MiB 空闲显存；不会终止其他进程。

配置与哈希见 [run_config.txt](../runs/formal_l2sp_baseline/run_config.txt) 与 [source_sha256.txt](../runs/formal_l2sp_baseline/source_sha256.txt)。正式入口为 [run_l2sp_formal.sh](../scripts/run_l2sp_formal.sh)。

正式命令保留 `--smoke_test` 参数，但它在固定 trainer 中只关闭 epoch 预览图生成，不改变 `--num_iters 20000`、更新循环或优化器；每支 20,000 次有效更新均由状态文件和最后的 `OPTIMIZER_UPDATE step=20000` 日志确认。

## 正式训练结果

**B0–B3 已全部完成，共 80,000 次 optimizer updates。** 正式总状态为 [COMPLETE](../runs/formal_l2sp_baseline/status.txt)。

| 分支 | 最终 EMA SHA256 | 运行耗时 (`real`) | 最后更新 anchor loss | Task Vector L2 / 相对 P10 |
|---|---|---:|---:|---:|
| [B0 `[0,250)` 状态](../runs/formal_l2sp_baseline/branch_00/status.txt) | `56ffc773…d77d1d2` | 9,318.31 s | `2.1341e-4` | 20.7358 / 0.2935 |
| [B1 `[250,500)` 状态](../runs/formal_l2sp_baseline/branch_01/status.txt) | `eea884e1…7b062d` | 9,204.40 s | `1.2938e-4` | 16.1883 / 0.2381 |
| [B2 `[500,750)` 状态](../runs/formal_l2sp_baseline/branch_02/status.txt) | `83305fa9…37f4f03` | 9,995.61 s | `8.2641e-5` | 12.9556 / 0.1938 |
| [B3 `[750,1000)` 状态](../runs/formal_l2sp_baseline/branch_03/status.txt) | `670e9fc6…626be26` | 9,597.65 s | `8.2604e-5` | 12.9545 / 0.1928 |

四支共享锚定参考逻辑 SHA256：`c0899726ad165d2120cf506b81d81b54fdbf8365c92195e540ac64fb24005dbb`。各支最终 noise loss 分别为 `0.01878223`、`0.01878493`、`0.01884394`、`0.01887261`；consistency loss 分别为 `6.967e-5`、`7.360e-5`、`7.849e-5`、`8.117e-5`；总 loss 均有限。

P13 Task Vector 范数为历史 P10 对照的约 19%–29%（按分支见上表）；这表明本轮训练轨迹中的参数偏移明显较小，但还不能单独说明生成质量会改善。四支完整命令、日志、checkpoint 与 GPU 前后快照分别保存在 `runs/formal_l2sp_baseline/branch_00` 至 `branch_03`；对应命令为同目录 `command.txt`。每支最终 EMA 文件 SHA 与状态标记一致；详细 P13/P10 范数与合并模型身份见 [merge registry](../runs/merged_models/merge_registry.json)。

四支 `real` 耗时总和为 `38,115.97 s`（约 `10.59 h`）；从 B0 启动到 B3 完成的墙钟时间约 14 h 49 min，含共享 GPU 等待。各分支启动/结束的 GPU 快照显示整卡共享占用约 `27.5–28.5 GiB`、空闲 `3.995–4.955 GiB`；这些读数包含其他用户进程，不应归因于本训练。本轮训练没有记录可靠的 per-process peak VRAM，因此不报告训练峰值。一次 B0 运行期间的 `nvidia-smi` process snapshot 曾显示训练 PID 使用 `3,348 MiB`，这只是单次观测值而非峰值。所有 GPU 访问均限定在授权 UUID。

四个最终 EMA 权重的完整 SHA256 保存在各分支 `status.txt`；训练器 SHA256 为 `532b469af876d8650395257c6131d3992306eb56d02791d57a6b7b86d0f0a4f5`，完整源码/基座/数据清单见 [source_sha256.txt](../runs/formal_l2sp_baseline/source_sha256.txt)。P10 EMA 基座 SHA256 为 `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`。本轮训练未发生中断；后处理阶段 checkpoint 导入问题及修复记录见 [evaluation_recovery_notes.txt](../runs/evaluation_recovery_notes.txt)。
