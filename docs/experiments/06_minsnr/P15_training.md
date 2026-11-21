# Min-SNR-5-DeMe 四专家训练证据

## 训练契约

训练 overlay 为 `../scripts/train_minsnr_deme.py`，由 P10 实际 Full DeMe trainer 复制，只对 epsilon 噪声损失增加逐样本 Min-SNR-5 权重，并额外记录 weighted loss、unweighted noise MSE 和权重统计。固定运行入口是 `../scripts/run_minsnr5_deme.sh`。P10 VainF EMA 基座 SHA256：`7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`；四支都从该同一基座独立初始化，seed `20261028`。

固定参数：Full U-Net 与 9 层 Projection 可训练，Teacher 冻结；B0 `[0,250)`、B1 `[250,500)`、B2 `[500,750)`、B3 `[750,1000)`；每支 20,000 optimizer updates；microbatch 16、gradient accumulation 4（名义 effective batch 64）；AdamW、LR `2e-4`、cosine scheduler、500-step warmup、FP32、模型 EMA、global timestep sampling ratio `0.4`、`gamma=5`。此外遵循 P10 的数据、噪声日程、Consistency Loss、optimizer 和 Checkpoint 恢复设置。

P10 对照训练入口和历史 branch 命令可在 `../../DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/branch_00/command.txt` 找到。正式 P15 每支的真实完整命令、源码哈希、日志、状态和 checkpoint 在 `../runs/minsnr5_full_finetune/branch_XX/`。四支已经完成。下表数值来自真实 `status.txt`、训练日志与最终 EMA checkpoint；原始文件已收录于本验收包。

## GPU 预检

公式核算与逐样本加权核对通过，见 `evidence/minsnr/formula_audit.json`。获准 V100 上以 B0 配置完成 5 个逻辑 optimizer updates，并从 checkpoint-4 恢复到逻辑第 5 步；恢复后的 EMA checkpoint 与基座相比，主干有 35,620,238 个元素变化，Projection 有 491,469 个元素变化。插入 9 个、共 491,520 参数的 identity Projection 后，固定输入下 Student 与原 U-Net 输出误差为 0。日志显示第一步 LR 因固定 500-step warmup 为 0，因此第一次 update 后 Student 参数未变；后续更新使主干与 Projection 均发生变化。预检期间实际计算了 6 次 update（首轮 5 次，恢复后从 step 4 重放 step 5），最终逻辑进度为 5；无预检 FID。峰值 CUDA allocated 为 1,896.5 MiB，reserved 为 2,041.3 MiB。详见 `evidence/minsnr/preflight_result.json` 与 `evidence/minsnr/identity_projection_audit.json`；运行命令及日志副本亦在 `evidence/minsnr/`。

## 四分支完成情况

| 分支 | 区间 | 更新数 | 最终 EMA checkpoint SHA256 | 训练进程秒数 | 峰值 allocated / reserved MiB | 平均加权噪声 loss | 平均未加权 MSE | 平均 timestep 权重 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| B0 | `[0,250)` | 20,000 | `253784ef913d177fcd1f17e64ae3d5d3c71d5b8bf29f573a142372c07d4944c1` | 7983.51 | 1901.5 / 2082.0 | 0.024491 | 0.064163 | 0.757210 |
| B1 | `[250,500)` | 20,000 | `27d751c2fe552e303b984e8d15288c0d411350fadae2eb246c6ff6f368503162` | 7812.65 | 1901.5 / 2082.0 | 0.014793 | 0.020544 | 0.965056 |
| B2 | `[500,750)` | 20,000 | `a230b442650ae6413f9d76974eb7948ca574af99e2dfa00f42e56a891563fd50` | 7856.32 | 1901.5 / 2082.0 | 0.007197 | 0.012958 | 0.965056 |
| B3 | `[750,1000)` | 20,000 | `5926576b26e10f2deb6a3c3287bda3f13480e9e3bd0e52c6ba9ffa70b42067c4` | 8093.97 | 1901.5 / 2082.0 | 0.005403 | 0.011166 | 0.965056 |

四支均有恰好 20,000 条有效 `OPTIMIZER_UPDATE` 记录；日志指标全有限、checkpoint SHA 与完成状态一致。每个完整训练日志、命令、状态、GPU 前后快照、SHA 和指标汇总已收在 `evidence/minsnr/branches/`。完整模型和 PNG 仍只留在 Linux 原始运行目录。

### Task Vector 与合并核验

| 分支 | Task Vector L2 | 相对基座参数 L2 |
|---|---:|---:|
| B0 | 67.414364 | 7.135006% |
| B1 | 67.644592 | 7.159372% |
| B2 | 65.198863 | 6.900521% |
| B3 | 65.636220 | 6.946810% |

合并仅使用预先指定 Equal `[0.25]*4` 和 scale 0.5 `[0.125]*4`。两个合并的权重 key/shape 与共同 EMA 基座完全匹配；公式最大绝对误差均为 `4.76837158203125e-7`，逐张量通过固定 helper 的 `allclose(rtol=1e-5, atol=1e-7)` 检查。初次外层合并断言误设 `1e-7`，比逐张量校验更严；修正为 `1e-6` 后重新合并、登记成功。该修正只放宽汇总浮点舍入门槛，没有改变 Task Vector 公式、权重或训练 checkpoint。过程记录见 `evidence/minsnr/branches/merge_audit_note.json` 和 `merge_run.log`。

### 训练耗时和资源

四支实际训练进程时间合计 **31746.45 秒（8.818 GPU 小时）**；四支按顺序连续运行，从 2026-11-17 08:24:38 UTC 到 17:13:49 UTC。每支均使用获准 Tesla V100-SXM2-32GB UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。训练进程峰值 allocated/reserved 均约 1,901.5/2,082.0 MiB；GPU 前后快照显示整卡 27,538 MiB 占用、4,955 MiB 空闲。整卡数据包含其他共享任务，不等于本训练进程显存。四支无 OOM、NaN 或异常退出。

**尾部梯度累积限制：** 每 epoch 有 3,125 microbatch，累积 4 时每 epoch 最后一次更新含一个 microbatch。沿用 P10 代码，不改该行为；报告中的 batch 64 是完整累积更新的名义有效 batch，尾部更新不具备 64 样本。

B0–B3 原始 `status.txt`、命令、GPU快照和训练日志可由压缩验收包查看；checkpoint 本体仍在 `../runs/minsnr5_full_finetune/branch_XX/output/checkpoint-20000/`。
