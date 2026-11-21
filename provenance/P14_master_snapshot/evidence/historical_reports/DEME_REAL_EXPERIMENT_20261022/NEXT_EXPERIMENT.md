# 下一步实验

## 已完成的 Baseline 补充

17 点粗搜索后补测的 12 个 0.25 单向 merge 系数转移，FID-5K 为 `15.00356–15.23567`，均差于 equal anchor `14.99459`；因此没有执行 50K 确认，等权 merge 保留。完整结果在 `evaluation/merge_refinement_20261023.json`。

## 已完成的 local-loss 灵敏度 probe

两次 10K CIFAR test held-out probe 使用相同图像和 checkpoint，noise/timestep seed 不同。第一次分支 utility 顺序 0 > 1 > 3 > 2，区间跨零；第二次完全反向，rank correlation `−1.0`，单 probe 的 2−0 CI 虽排除零，但与第一次方向相反。两次逐图 utility 平均后，最高与最低差的 95% 区间仍跨零。结论是当前 local-loss utility 排序不稳定，不能据此选 MA-BA 接收/捐出支。数据在 `runs/formal_baseline_20261022/ma_ba_heldout_loss_20261023/` 与 `ma_ba_heldout_loss_20261024/`。

## 已完成 5K 筛选与 50K 确认

为绕开不稳定的 loss 排序，用已有 checkpoint 比较 equal 10K 与 B0/B2 的两个反向转移；两个方向都预先纳入，不从 probe 结果里挑方向。三组均为 40K 选中 updates，merge 权重固定 `(0.25,0.25,0.25,0.25)`，5K FID 筛选已完成：

- Equal: `(10K,10K,10K,10K)`, FID-5K `15.163545`。
- B0 +2K / B2 −2K: `(12K,10K,8K,10K)`, FID-5K `15.246627` (`+0.083081`)。
- B2 +2K / B0 −2K: `(8K,10K,12K,10K)`, FID-5K `15.082217` (`−0.081329`)。

50K 配对确认已完成。Equal `(10K,10K,10K,10K)` FID-50K 为 `10.521880`；Skew B2 +2K / B0 −2K `(8K,10K,12K,10K)` 为 `10.470781`，差值 `Skew − Equal = −0.051099`。每组 50,000 张，DDIM-50、共同 seed `20261026`、相同 CIFAR-10 train reference 和等权 merge。两边 PNG 数量核实无误，合并公式误差均为 `2.384185791015625e-07`。结果 JSON 标记 `completed`；原始日志和样本路径不变。

这三个 checkpoint 组合来自已完成的 20K 轨迹；事后选择的 40K 前缀不能代表真实训练只花了 40K updates，也不是 online allocation。按训练日志测得，B0 接收/B2 捐出方案相对 equal 多约 13 active GPU 秒；反向方案少约 103 秒。因此报告 update count 与 active seconds 两项，不称为等 GPU 时间实验。

## 已完成：Merge-aware utility 校准（无训练）

使用已有 8K/10K/12K branch checkpoint，以 Equal 10K 为 anchor；每次仅替换一个分支到 8K 或 12K，其他三支固定 10K。Equal 加八个扰动模型，各在 seed `20261029`、`20261030` 下生成 4,096 张，固定 DeMe 等权合并、DDIM-50 与 CIFAR reference。全程无训练，共 73,728 张新校准图，未重跑既有 50K 样本。9 个 merge 均通过公式核验，max abs error `2.384185791015625e-07`。

| Branch | `FID_8K` calibration/validation | `FID_12K` calibration/validation | `FID_8K − FID_12K` calibration/validation |
|---|---:|---:|---:|
| B0 | 16.395939 / 16.407978 | 16.440375 / 16.452991 | `−0.044436 / −0.045012` |
| B1 | 16.448191 / 16.459752 | 16.446715 / 16.455309 | `+0.001476 / +0.004443` |
| B2 | 16.611357 / 16.626156 | 16.414468 / 16.428019 | `+0.196889 / +0.198137` |
| B3 | 16.458323 / 16.471171 | 16.486572 / 16.501528 | `−0.028250 / −0.030357` |

以 `(FID_8K−FID_12K)/8K→12K checkpoint wall seconds` 定义边际 utility，两个 bank 的分支点估计排序一致：**B2 > B1 > B3 > B0，Spearman ρ=1.0**。B2 多 4K 更新后 FID-4K 下降约 `0.197–0.198`；B0、B3 的额外更新分别使 FID-4K 上升约 `0.045`、`0.028–0.030`；B1 变化接近零，其第二名不应读作显著优势。耗时分母是训练日志的 checkpoint 间墙钟时间，不是共享 GPU 上无法归属的进程 active GPU 秒。4K FID 仅用于两 bank 下的排序校准，不作为正式质量指标。

结果文件为 `evaluation/merge_utility_calibration_20261024/result.json`，配置和 hash 在同目录 `plan.json`。逐项核实了 9 个模型、18 个 bank、每 bank 4,096 张/256 个 batch marker。

18 个 bank 的采样墙钟合计 `11,519s`（约 `3.20h`），FID 提取 `183s`，merge `20s`；这是两套 bank 的离线校准成本，不能视为独占 GPU-active 秒。此成本信息会计入在线策略预算，不作为停止方向的理由。

## 下一项实验：在线分配训练对照（需要新训练）

校准支持将 merge-aware finite-difference utility 进入在线策略对照，但还没有证明它跨训练 seed 有效。该对照已于 2026-10-24 启动，计划目录为 `runs/ma_ba_online_allocation_20261024/`，执行记录见其中 `PROGRESS.md` 与 `plan.json`。

每个训练 seed 的四个 timestep 分支先共享同一 12K 更新前缀，保留 8K/10K/12K checkpoint，再比较 Equal、固定 Skew、local-loss allocation、merge-aware utility allocation。固定 Skew 的后续算力份额按原 `(8K,10K,12K,10K)` 比例设为 `(20%,25%,30%,25%)`。Local-loss utility 用两套 CIFAR-10 test timestep/noise bank 计算 held-out DeMe objective 的边际下降；merge-aware utility 用 equal-10K merge anchor 的分支 8K/12K finite difference，每个 candidate 共用两套 2,048 张生成 bank。正 utility 归一化分配；local 两套 probe 的最高和最低分支不一致、merge 两个 bank 的最高 utility 分支不一致或全部 utility 非正时回退 Equal。

使用 3 个配对训练 seed。以每进程 `nvidia-smi pmon` 的 SM 利用率积分近似 GPU-active compute，并同时记录墙钟和显存。每 seed 的 post-prefix GPU 时间预算按 `B=max(T_merge-proxy + T_8K-training, T_local-probe + T_8K-training)` 锁定，其中 `T_8K-training` 是四个分支各追加 2K（合计 8K updates）的实测 GPU-active 时间。各臂都使用相同总 GPU-active 时间，utility 评估时间计入对应 adaptive 臂，故有效更新数会不同并单独报告；续训每 2K updates 保存 checkpoint。最终使用未参与分配决策的独立 50K latent bank 评估每臂 FID。该设计检验 utility 能否在计入评估开销后改善质量/算力效率，不把一次固定 Skew 的微小 FID 差异视为算法有效。

## FID 解释边界

本地 raw DDPM FID 为 13.36353，DeMe 为 10.48794；同协议差 2.87559，但都高于论文的 4.42/3.51。论文与本地都报告 50-step DDIM、50K 样本，并使用 `pytorch-fid==0.3.0`；官方仓库也提供 CIFAR stats 文件。该 reference 的 split/预处理 provenance 未注明，timestep 精确序列也未由论文充分锁定。已确认本地训练冻结 U-Net、只更新 adapter，而公开 DeMe trainer 的 optimizer 接收整个模型参数；这影响 DeMe 对照的可比性，但解释不了 raw DDPM 控制组的差距。现有证据不足以将约 7–9 FID 差距归因于单一根因；见 `BASELINE_RESULT.md` 的逐项核对。后续本地实验沿用固定协议作内部比较，不称为严格论文复现。

## 2026-10-27 更新：首个在线分配 seed 已完成

在线四臂对照的 seed `20261031` 已完成：Equal FID-50K `10.731214`；Fixed-skew `10.748534`（差值 `+0.017320`，paired bootstrap 95% CI `[-0.005630,+0.040679]`）；Local-loss `10.837488`（`+0.106274`，CI `[+0.069813,+0.142374]`）；Merge-aware `10.799407`（`+0.068193`，CI `[+0.001587,+0.127454]`）。Bootstrap 使用 1,000 次对齐图像索引重采样，仅估计固定模型条件下的采样不确定性；不估计训练种子不确定性，区间也未对三个对比做多重比较校正。详细结果与特征产物在 `runs/ma_ba_online_allocation_20261024/common_seed_20261031/evaluation/paired_fid_bootstrap_50k_seed20261401/`。

**当前判断：** 这一 seed 未显示任何非均匀分配优于 Equal；Local-loss 明显较差，Merge-aware 也偏差，Fixed-skew 与 Equal 的微小差值不能区分。当前目录仅有这一个训练 seed。最有价值的下一步是按锁定协议再完成两个独立配对训练 seed，保持同一预训练起点、各 seed 内共享前缀、四个 allocation arm、固定合并规则和独立 50K 样本协议，比较跨 seed 的 FID 差值及实际 SM-active 秒；在这之前不实现更多信号或宣称 MA-BA 有效。

## 2026-10-25 status: first paired seed is queued at the GPU-memory gate

For seed `20261031`, all four 12K common prefixes and both local-loss probes are complete. The merge-aware finite-difference probe also completed all nine candidates in two 2,048-sample banks. Its branch ranking was identical across banks (B1 > B0 > B2 > B3); local-loss probes disagreed on the top branch, so the pre-registered local-loss arm uses Equal. The allocation planner locked the four arm budgets and wrote `common_seed_20261031/evaluation/allocation.json` before any final FID was read.

GPU0 was selected after a fresh query found 4,955 MiB free there versus 2,500 MiB on GPU1; other compute processes were present on both. Equal/B0–B2 each completed 20,100 updates with exit 0 (wall 2,288/2,318/2,322 s; per-process SM-active 1,413.57/1,414.95/1,413.62 s; peak memory 4,936/4,934/4,932 MiB). Equal/B3 previously OOMed at 12,003 from the common 12K checkpoint; PyTorch reported 99.88 MiB free while requesting 96 MiB. At the user's direction, the queue retried with unchanged settings at 4,955 MiB free. It passed the prior failure point and reached 12,205 updates at 09:20 HKT without another OOM. Queue session 51596 is active; the final-FID watcher still waits for all four arms, and the locked allocation/final-bank separation remains unchanged.

## 2026-10-26 execution update

The Equal, fixed-skew, and local-loss arms now have all four target checkpoints. Merge-aware B0 is done at 14.5K; B1 is training toward 17.5K and was at 13,077 at 15:00 HKT. B2/B3 reuse the common 12K checkpoints. No 50K FID has run; the existing evaluator watcher remains queued.

Actual post-prefix SM-active time exceeded the planned B=`5,176.845` for completed arms: Equal `5,656.03`, fixed-skew `5,660.27`, local-loss `5,581.45` including its signal. The estimated per-update cost from the shared prefix was low relative to continuation. Merge-aware has spent `4,531.36` including signal and current training, with B1 still running. Report actual costs and treat the planned compute matching as approximate; do not alter locked branch targets after seeing any final FID.

## 2026-10-26 update: all arm checkpoints complete

For seed `20261031`, Equal, fixed-skew, local-loss, and merge-aware have all reached their locked targets. The first Equal FID attempt failed at import because the watcher omitted the patched Diffusers/runtime `PYTHONPATH`; it generated no samples. The launcher is fixed and the queue restarted. Equal merge/formula validation passed and 50K sampling is active (560/50,000 images at 15:58:59 HKT); no FID is available yet. The evaluator will proceed through the remaining arms sequentially. Final analysis must use realized SM-active time, since completed-arm costs exceeded the planned estimate.
