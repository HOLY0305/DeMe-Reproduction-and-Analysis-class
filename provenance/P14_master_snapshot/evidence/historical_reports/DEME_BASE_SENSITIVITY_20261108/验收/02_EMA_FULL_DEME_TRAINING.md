# EMA 基座 Full DeMe 训练记录

## 基座准备

本轮没有直接拿 P8 EMA 文件改写任何历史模型。`scripts/prepare_ema_base.py` 使用固定 Google CIFAR U-Net 结构作为 loader，以 P8/P9 已认证的 VainF EMA tensor state 覆盖参数；attention 的 48 个 key 名按已验证映射转换。严格加载 328/328 张量、保存后重新加载逐张量相等，源 EMA 与 Hub 资产均未修改。

- 原始 VainF EMA tensor SHA256：`6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3`
- EMA release archive SHA256：`f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3`
- P10 flat snapshot tensor 文件 SHA256：`7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`
- 原 U-Net：35,746,307 参数；9 层 identity Projection：491,520 参数；完整 Student：36,237,827 参数。
- 对相同确定性输入，插入 Projection 后与 EMA 原模型前向最大绝对差为 0。

完整细节见 `../assets/ema_converted_base/p10_base_manifest.json`。

## 最小 GPU 预检

运行入口沿用 `DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py`，源码 SHA256 `33cb0ae2a5a0279bb2ed215621a3facc9d2b666b4a48fd58dc4aa63ed607faed`。GPU 预检在已授权 V100 上实际训练 2 次 effective optimizer updates（B0、micro-batch16×累积4）；为确保预检能产生非零参数更新，短预检关闭了 500-step warmup，正式分支仍使用 500 warmup。

- Loss/consistency loss 有限，实际更新 step 1 和 2。
- 第一次反向有 337/337 个可训练参数张量非零梯度；第一次 optimizer update 修改 337/337 个张量，包含 U-Net 主干和 `adapter_list.0`–`adapter_list.8`。
- Teacher 在既有 trainer 中 `requires_grad_(False)`、`eval()` 并通过 `teacher_forward_no_grad` 前向；AdamW 输入列表仅由 Student 的 `requires_grad` 参数组成。
- Step-2 Accelerate checkpoint 和 `unet_ema_lora/diffusion_pytorch_model.bin` 成功写出；恢复状态所需 model、optimizer、scheduler、sampler、RNG 和 EMA state 均在 checkpoint 内。
- 预检峰值 1,988,513,792 bytes allocated、2,181,038,080 bytes reserved（约 1.85/2.03 GiB）。
- 命令和日志：`../runs/preflight_ema_full/branch_00/command.txt`、`train.log`。

## 正式四分支

固定运行入口：`../scripts/run_ema_full_deme.sh`。它复用已验证 Trainer，不更改损失或网络；每支从同一个 P10 EMA base 独立初始化，seed 均为 `20261028`，有效 batch64、FP32 micro-batch16×4、AdamW(0.95,0.999; wd=1e-6; eps=1e-8)、LR2e-4、cosine/500 warmup、p=0.4、完整 U-Net+9 Projection、Teacher 冻结、EMA、每1,000步 checkpoint。

命令保留 `--smoke_test` 参数，但源码中它只跳过训练期间的图像预览；正式更新数由 `--num_iters 20000` 控制，不会缩短训练。

| 分支 | 区间 | 更新数 | 状态 | checkpoint SHA256 |
|---|---|---:|---|---|
| B0 | [0,250) | 20,000 | 完成；2026-11-08 12:58:57–15:07:10 UTC | `80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5` |
| B1 | [250,500) | 20,000 | 完成；2026-11-08 15:07:10–17:15:52 UTC | `ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d` |
| B2 | [500,750) | 20,000 | 完成；2026-11-08 17:15:52–19:23:56 UTC | `5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e` |
| B3 | [750,1000) | 20,000 | 完成；2026-11-08 19:23:56–21:35:33 UTC | `2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5` |

四支正式训练均恰好记录 20,000 个 `OPTIMIZER_UPDATE`，合计 80,000 次有效更新；每支 checkpoint 文件约 145,081,551 bytes。日志记载的进程耗时分别为 7,692.13、7,720.92、7,682.62、7,895.67 秒，总计 30,991.34 秒（8.61 小时）。各支 GPU 峰值相同：1,994,051,584 bytes allocated、2,181,038,080 bytes reserved（约 1.86/2.03 GiB）。训练期间没有因显存不足中断；共享 GPU 上的其他任务未被停止。

实际脚本和完整逐支命令见 `../scripts/run_ema_full_deme.sh` 与各分支 `../runs/ema_full_finetune_baseline/branch_00/command.txt` 至 `branch_03/command.txt`；完整日志位于各自 `train.log`，状态文件记录最终 checkpoint 哈希。整个序列汇总在 `../runs/ema_full_finetune_baseline/run_sequence.log`。

启动顺序日志：`../runs/ema_full_finetune_baseline/run_sequence.log`。每支精确 `command.txt`、训练日志、GPU 前后记录、source/config hash、定期与最终 Accelerate checkpoint 均保留在其 branch 目录。中断后执行同一 runner；它从最近完整 checkpoint 恢复，已完成的分支会跳过。

短预检结果不计入正式训练更新预算。所有 EMA Task Vector 与后续合并都以同一份 EMA 基座为共同起点；这里没有复用任何 non-EMA 分支或 Adapter-only 权重。
