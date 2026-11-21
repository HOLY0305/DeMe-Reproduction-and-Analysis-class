# MA-BA 分支预算探索

## Held-out local-loss probe

问题：DeMe 当前目标的 held-out 边际改善/秒能否稳定排序四个 timestep 分支？在 10,000 张 CIFAR-10 test 图上，按训练目标比例抽 40% global、60% branch-local timestep，用固定噪声/timestep 对比每支 EMA checkpoint 8K、10K、12K 的 `MSE(student_eps, noise) + MSE(student_eps, teacher_eps)`。两个 probe 使用同一测试图像和检查点，噪声/timestep 使用独立 seed。

| 分支 | seed 2026102300：8K→10K→12K 目标 | 效用/秒 (SE) | seed 2026102400：8K→10K→12K 目标 | 效用/秒 (SE) |
|---|---|---:|---|---:|
| 0 | .06837378 → .06837215 → .06837200 | `+1.496e-9` (`3.137e-9`) | .06842884 → .06843554 → .06843998 | `−9.398e-9` (`3.266e-9`) |
| 1 | .02141391 → .02141062 → .02141248 | `+1.195e-9` (`2.536e-9`) | .02235810 → .02236196 → .02236007 | `−1.669e-9` (`2.588e-9`) |
| 2 | .01340436 → .01340563 → .01340588 | `−1.357e-9` (`2.352e-9`) | .01332788 → .01332675 → .01332618 | `+1.560e-9` (`2.356e-9`) |
| 3 | .01091698 → .01091601 → .01091581 | `+1.029e-9` (`2.290e-9`) | .01158109 → .01158240 → .01158254 | `−1.281e-9` (`2.136e-9`) |

Seed 2026102300 的点估计排序为 0 > 1 > 3 > 2；最高与最低差 `2.853e-9/sec`，SE `3.904e-9/sec`，95% 区间 `[-4.799e-9, 1.051e-8]`，跨零。Seed 2026102400 的排序完全反转为 2 > 3 > 1 > 0，Spearman rank correlation 为 **−1.0**；该 probe 单独的 2−0 paired 差为 `10.958e-9/sec`，95% 区间 `[3.111e-9,18.805e-9]`。这次 CI 虽排除零，但与第一组方向相反。

按每张图对两次独立 noise/timestep utility 取平均后，点估计为 B2 > B3 > B1 > B0；B2−B0 差 `4.052e-9/sec`，SE `2.885e-9/sec`，95% 区间 `[-1.603e-9,9.708e-9]`，仍跨零。两次复测使用相同 test 图像，因此该平均只降低 probe 抽样噪声，不能作为独立图像集确认。

**判断：当前 local-loss 边际效用排序对 noise/timestep 抽样不稳，不能作为 MA-BA 分支分配信号。**第二 probe 的显著方向反转不构成支持。当前证据不能说明所有非均匀分配都不会改变 FID；它只否定了“用这项单 probe utility 直接挑接收/捐出支”的可靠性。两个结果及逐样本数组分别在 `runs/formal_baseline_20261022/ma_ba_heldout_loss_20261023/` 和 `ma_ba_heldout_loss_20261024/`；第二次 probe 峰值 0.482 GB allocated / 0.524 GB reserved。

## 后验分支时长筛选与 50K 确认

为绕开不稳定的 loss 排序，用现有 8K/10K/12K checkpoint 对 B0 与 B2 做**双向 2K 转移**，并和 equal 10K 比较；两个方向都预先锁定，避免从任一 probe 选方向。固定 5K samples、DDIM-50、seed `20261025`、等权 DeMe merge：

- Equal: `(10K,10K,10K,10K)`，合计 40K updates。
- Skew 0→2: `(12K,10K,8K,10K)`，合计 40K。
- Skew 2→0: `(8K,10K,12K,10K)`，合计 40K。

三者固定同一原始模型、DeMe merge、权重 `(0.25,0.25,0.25,0.25)`、50-step DDIM 和 FID reference。筛选结果：

| 方案 | 更新数 (B0,B1,B2,B3) | FID-5K | 相对 equal |
|---|---|---:|---:|
| Equal | `(10K,10K,10K,10K)` | `15.163545` | — |
| B0 +2K / B2 −2K | `(12K,10K,8K,10K)` | `15.246627` | `+0.083081` |
| B2 +2K / B0 −2K | `(8K,10K,12K,10K)` | `15.082217` | `−0.081329` |

Skew 候选通过 5K 筛选后，Equal 与 B2 +2K / B0 −2K 使用独立 seed `20261026` 各生成 50K samples。结果如下：

| 方案 | FID-50K | Skew − Equal |
|---|---:|---:|
| Equal `(10K,10K,10K,10K)` | `10.521880` | — |
| B2 +2K / B0 −2K `(8K,10K,12K,10K)` | `10.470781` | `−0.051099` |

结果 JSON 标记 `completed`；两边样本目录均核实有 50,000 张 PNG，使用相同 CIFAR-10 train FID reference、DDIM-50、seed `20261026`、merge weights `(0.25,0.25,0.25,0.25)`。两个 merge 的公式最大误差均为 `2.384185791015625e-07`。完整配置、hash 和产物路径在 `evaluation/horizon_sensitivity_20261023.json`，日志在 `runs/formal_baseline_20261022/horizon_sensitivity_20261023.log`。5K 筛选和独立 50K 评估方向一致，但绝对差值很小。

这是一项**有效的探索性模型质量比较**：50K 使用未参与 5K 筛选的 seed，候选的样本数和 FID 协议一致。边界是两组由同一批已训练到 20K 的分支轨迹取后验 checkpoint 前缀，只有一个训练轨迹和一个确认采样 seed；它不检验真实在线分配，也不能证明等 GPU 预算收益或跨训练 seed 稳健性。

按更新数看，三组均为 40K selected updates；实际训练却是在完整 20K branch 后回看并选取前缀，故不能宣称候选实际只耗费 40K 更新，也不能称为 online allocation。日志测得两个 skew 相对 equal 的 active training time 分别为 `+13s` 和 `−103s`；不是严格 GPU 秒匹配。该实验只探测后验 checkpoint horizon 敏感性。

## Novelty 判断与算力决定

ARIS `analyze-results` 和 `experiment-plan` 的观察—假设—区分性实验结构用于限制本轮范围。`notes/MA_BA_NOVELTY_REVIEW.md` 的初筛为 MEDIUM / PROCEED WITH CAUTION（5/10）：相邻工作已经涉及 expert 训练时长、trajectory soup 和 merge-aware training。local-loss probe 的分支排序完全反转，不能作为控制信号。时长敏感性方向在独立生成 seed 下复现，但只有单训练轨迹；下面的 FID bootstrap 条件于固定模型，不能替代独立训练 seed。

### 现有同图 FID 的抽样不确定性

从 Equal 与 Skew 已保存的 100K 张 PNG 提取相同 Inception pool3 特征后，按共同初始 latent 的样本索引进行成对非参数 bootstrap；成对关系由相同 50K 文件名顺序、共同 seed `20261026`、每批相同 `seed+batch_index` 规则、DDIM `eta=0`（无逐步随机噪声）核实。没有重新生成图像。固定本地 FID reference 下，保存结果差为 `−0.051099`；从特征数组重算为 Equal `10.521874`、Skew `10.470794`、差 `−0.051080`。200 次成对 bootstrap 的 Δ(Skew−Equal) 均值 `−0.052105`、SE `0.017155`、95% percentile 区间 `[-0.082105,−0.017410]`；200 个重采样中 98.5% 的差小于零（这不是 p 值）。同一图像改用官方仓库 CIFAR stats 得 Equal `10.524300`、Skew `10.473187`、Δ `−0.051113`。详细结果、特征 SHA256 和双 reference 点分数在 `runs/formal_baseline_20261022/evaluation/paired_fid_sampling_uncertainty.json`，特征缓存为 `evaluation/horizon_sensitivity_20261023/paired_inception_pool3_seed20261026.npz`。

因此，0.0511 的点差大于这次固定 reference、固定模型条件下的图像抽样波动；它不是单纯由这两组 50K latent 抽样造成的。但候选方向先经过 5K 筛选、只来自同一训练轨迹，而且 bootstrap 不含训练 seed、reference 样本估计误差或候选选择不确定性。可支持“该次后验 Skew merge 的 FID 低于 Equal”这一有限结论，不能据此宣称分支时长分配总体有效或在线 MA-BA 有效。

### Merge-aware utility 校准（无训练）

对四个分支分别把 Equal 10K anchor 的单一分支替换为 8K 或 12K checkpoint，共 8 个 counterfactual merge 加 Equal anchor；其余分支 checkpoint 固定 10K，权重固定 `(0.25,0.25,0.25,0.25)`。使用两套独立初始 latent bank（seed `20261029` 与 `20261030`），每个候选每 bank 生成 4,096 张，DDIM-50、`eta=0`，FID reference 和 Inception 实现均沿用本地固定协议。没有训练；全部 18 个候选-bank 组完成。Merge 公式最大绝对误差均为 `2.384185791015625e-07`，每组 4,096 张及 256 个完成标记均核实。

Utility 定义为 `(FID_8K − FID_12K) / 8K→12K 训练间隔秒数`；正值表示给该分支更多更新后 FID 降低。训练间隔来自原训练日志 checkpoint 保存时间：B0 `1184s`、B1 `1168s`、B2 `1153s`、B3 `1132s`。B2 跨两次实际训练区间求和。共享 GPU 日志不能将设备忙碌时间归属于本进程，因此这是更新区间墙钟秒，不伪称 GPU-active seconds。

| 分支 | FID-4K @ 8K：校准 / 验证 | FID-4K @ 12K：校准 / 验证 | FID 改善 `8K−12K`：校准 / 验证 | Utility 排序 |
|---|---:|---:|---:|---:|
| B0 | 16.395939 / 16.407978 | 16.440375 / 16.452991 | `−0.044436 / −0.045012` | 4 |
| B1 | 16.448191 / 16.459752 | 16.446715 / 16.455309 | `+0.001476 / +0.004443` | 2 |
| B2 | 16.611357 / 16.626156 | 16.414468 / 16.428019 | `+0.196889 / +0.198137` | 1 |
| B3 | 16.458323 / 16.471171 | 16.486572 / 16.501528 | `−0.028250 / −0.030357` | 3 |

两个 latent bank 的 utility 排名完全一致，Spearman `ρ=1.0`：`B2 > B1 > B3 > B0`。幅度也一致：B2 的 8K→12K 更新改善 FID 约 `0.197–0.198`；B0、B3 的额外更新使 FID 分别变差约 `0.045`、`0.028–0.030`；B1 的变化很小。FID-4K 的绝对值有有限样本偏差，因此这里只用相同 bank 下的候选差值与排序，不将其作为最终质量指标。

这比 local/global epsilon-loss proxy 多了一项支持：**直接在合并模型生成分布上测得的边际 utility 排序，对这两套采样 seed 稳定。**它仍基于同一训练轨迹、两个样本 seed，且不是在线决策；不能证明策略跨训练 seed 有效，也没有捕捉同时调整多个分支时的交互。完整配置、逐模型 FID、权重 hash、采样耗时和样本路径在 `evaluation/merge_utility_calibration_20261024/plan.json` 与 `result.json`。

这次校准的测量成本也已记录：18 个 bank 合计采样墙钟 `11,519s`（约 `3.20h`），FID 特征提取 `183s`，合并 `20s`，整段候选墙钟约 `3.26h`。这是两套 bank、9 个候选的离线成本；共享设备日志不能归属独占 GPU-active 时间。成本不否决研究，但说明在线实验应计入评价开销，并需要检验较小代理 bank 或减少决策频率是否仍保留 utility 排序。

### Merge 后全局 loss proxy 检查

为检验一个无需训练的候选信号，在 CIFAR-10 held-out test 10K 图像上，用相同噪声/timestep 评估三个已有 merge 的 uniform-over-timestep epsilon-prediction loss（每个 timestep 10 张；5,000 次成对图像 bootstrap）。Equal loss=`0.0287384279`。B0 +2K / B2 −2K 的 loss 点估计更低 `−1.97e-7`，但其已有 FID-5K 更差 `+0.083081`；B2 +2K / B0 −2K 的 loss 点估计更高 `+1.494e-6`，但 FID-5K 更好 `−0.081329`、FID-50K 更好 `−0.051099`。两项 loss 差的区间分别为 `[-1.752e-6,1.345e-6]` 与 `[-9.117e-8,3.048e-6]`，均跨零。这个全局 epsilon-MSE 的点估计未按 FID 排序，且差异相对抽样误差很小，不能作为当前可靠控制信号；这不代表所有 merge-aware utility 都无效。数据在 `evaluation/merged_validation_loss_horizon_20261024.json` 及相邻 NPZ。

### 更新后的研究判断

问题 A（训练时长分配能否影响 merge 质量）：有一项方向一致、对同模型生成图抽样较稳健、但来自单训练轨迹且经 5K 预筛选的探索观察。它说明分配改变可能影响合并质量，需独立训练 seed 验证，当前不能估计跨训练 seed 的可复现收益。

问题 B（能否用可靠信号主动选预算）：现有结果开始支持“合并分布的有限差分效用”作为候选信号：其四支点估计排序在两个独立 latent bank 上一致，而 branch-local loss 不稳定、global epsilon-MSE 的点排序不对齐。B1 的正向差很小，不能把四支完全排序解读为显著差异。证据仍未验证在线策略，也未覆盖训练 seed；A 的静态 Skew 观察和当前 utility 校准均不能冒充 MA-BA 的在线收益。

所以**不应因当前小幅 Skew 或算力成本而停止 MA-BA，也没有依据宣称 MA-BA 已有效**。下一步应进行受控在线训练对照，检验该 utility 是否在真实更新中选出更好的分配：Equal、固定 Skew `(8K,10K,12K,10K)`、当前 local-loss allocation、merge-aware utility allocation 四臂；同一初始化与训练实现，至少 3 个独立训练 seed，以实际 GPU 秒匹配总预算并计入 utility 评估开销；utility arm 只能使用分配校准 bank，最终使用独立 50K latent bank 评估。为避免把约 3.2h 离线打分成本隐藏在算法里，该对照还应报告 utility bank 的尺寸与调用次数；是否用更小 bank，先按独立 FID 排序校准来定。该训练对照才能回答 MA-BA 的在线收益与跨训练 seed 可复现性；本轮只完成了无训练校准。

相关近邻包括 [From Memorization to Parameter Interference](https://arxiv.org/html/2506.14126v2)、[Trajectory Soup](https://arxiv.org/html/2609.37169v1)、[Are we Merging the Right Models?](https://arxiv.org/abs/2607.11997)、[SMAT](https://arxiv.org/abs/2609.33437) 与 [Adaptive Non-Uniform Timestep Sampling](https://openaccess.thecvf.com/content/CVPR2025/html/Kim_Adaptive_Non-Uniform_Timestep_Sampling_for_Accelerating_Diffusion_Model_Training_CVPR_2025_paper.html)。这是初步 novelty screen，不是穷尽式综述。

## Online allocation run: first seed utility and current status (2026-10-25)

Seed `20261031` has four common 12K branch prefixes. The pre-registered merge-aware probe reused those checkpoints, formed an Equal-10K anchor plus eight one-branch 8K/12K counterfactuals, and evaluated two common-latent banks of 2,048 images per candidate. All nine candidates and both bank FIDs are saved in `runs/ma_ba_online_allocation_20261024/common_seed_20261031/evaluation/merge_utility_20261031/result.json`; no training or sampling was repeated during recovery. The probe initially failed only during aggregation because an SM-active run looked up the wall-time field. That key mismatch is fixed in the source and the result was reconstructed from saved FIDs and existing checkpoint/pmon records.

| Branch | FID-8K cal / val | FID-12K cal / val | FID-8K − FID-12K cal / val | SM-active s per 4K updates |
|---|---:|---:|---:|---:|
| B0 | 23.837093 / 23.808694 | 23.813547 / 23.774173 | +0.023545 / +0.034521 | 633.74 |
| B1 | 23.872325 / 23.860972 | 23.813400 / 23.791864 | +0.058924 / +0.069108 | 634.37 |
| B2 | 23.819367 / 23.802182 | 23.852428 / 23.834594 | −0.033061 / −0.032412 | 633.87 |
| B3 | 23.783736 / 23.774739 | 23.838700 / 23.832997 | −0.054965 / −0.058257 | 635.93 |

Both bank rankings are B1 > B0 > B2 > B3 (Spearman `ρ=1.0`). Positive values mean the 8K→12K interval lowered FID. The allocation rule therefore assigned shares B0/B1/B2/B3 = `[0.3122, 0.6878, 0, 0]`; the local-loss rule fell back to Equal because its two probes disagree on the top branch. These are bank-stable rankings for one explicitly seeded trajectory, not final-quality estimates or training-seed statistics. The rank differs from the older offline calibration (B2 > B1 > B3 > B0); that older formal-baseline command omitted `--seed` (the trainer default is `None`), so this discrepancy is suggestive of trajectory sensitivity, not a clean replicated seed comparison.

The planner charged signal time against a common post-prefix budget of `5,176.845` SM-active seconds. It scheduled continuation updates per branch as Equal `[8,100,8,100,8,100,8,100]`, fixed-skew `[6,500,8,100,9,800,8,100]`, local-loss `[7,000,6,900,6,900,6,900]`, and merge-aware `[2,500,5,500,0,0]`. Final branch-update targets and the locked calculation are in `evaluation/allocation.json`. A live check found 4,955 MiB free on GPU0 and 2,500 MiB on GPU1, with other compute processes on both; I selected the already-authorized GPU0. Equal/B0–B2 each completed 20,100 updates with exit 0 (wall 2,288/2,318/2,322 s; SM-active 1,413.57/1,414.95/1,413.62 s; peak process memory 4,936/4,934/4,932 MiB). B3 first resumed from 12K but hit CUDA OOM at step 12,003; PyTorch reported 99.88 MiB free while requesting 96 MiB. At the user's direction, I restarted it unchanged at 4,955 MiB free using the original 4,900 MiB queue gate. It passed the previous failure point and reached 12,205 updates at 09:20 HKT (loss `0.000203`, KD loss `0.0000149`), with no new OOM. Current queue session is 51596; the 50K evaluation watcher remains queued behind all four arms.

**Interim conclusion:** within this seed, merged-generator finite differences provided a more stable branch ranking than held-out local loss and selected a nonuniform allocation. Whether that allocation improves final FID or quality per compute remains untested; the pre-registered four-arm continuation and held-out 50K evaluation are the decisive next evidence.

## Online four-arm status update (2026-10-26 15:00 HKT)

Equal, fixed-skew, and local-loss have all completed their locked branch targets. Merge-aware B0 is complete at 14.5K; B1 is active at 13,077/17,500, and B2/B3 will reuse their common 12K checkpoints. No final FID has been read. The 50K evaluator remains queued behind this sequence.

Observed post-prefix compute differs from the pre-run estimates: Equal `5,656.03` SM-active s (9,247 wall s), fixed-skew `5,660.27` (9,282 wall s), and local-loss `4,840.95` training + `740.50` signal = `5,581.45` SM-active s (7,902 training wall s), compared with planned B=`5,176.845`. The continuation update rate exceeded the 8K→12K prefix estimate. Merge-aware has currently spent `4,531.36` SM-active s including its proxy and ongoing branch training. Final comparisons will report realized compute and must not claim exact budget matching; the locked arm checkpoints and final evaluation protocol remain unchanged.

## First seed training completed; final FID evaluation in progress (2026-10-26)

All four allocation arms reached their locked endpoints. Merge-aware uses B0/B1 at 14.5K/17.5K and reuses B2/B3 at 12K. The first Equal FID attempt failed before merge or sampling because the evaluation watcher lacked the patched Diffusers/runtime `PYTHONPATH`; I fixed the launcher and restarted the queue. Equal's merge and formula validation now pass, and its independent 50K bank is being generated. At 15:58:59 HKT, 560/50,000 images and 35 batch markers were present. No final FID is available yet; the other three arms remain queued. The realized per-arm GPU-active costs recorded above exceed the planned budget estimates, so final interpretation must include those actual costs.

## First two 50K allocation results (2026-10-26 20:19 HKT)

Equal completed at FID-50K `10.73121413090621`; fixed-skew completed at `10.748534113009327`, a fixed-skew-minus-Equal difference of `+0.0173199821`. Both use 50,000 samples, 50-step DDIM, sample seed `20261401`, and the same saved CIFAR-10 reference statistics. The fixed-skew result is marginally worse in this one-seed run; this is preliminary evidence only and does not estimate training-seed uncertainty. Its merge passed the formula check with maximum absolute error `2.38e-7`. The sequential evaluator has moved to local-loss, with its merged model ready and 400/50,000 samples generated as of 20:19:51 HKT. Local-loss and merge-aware FIDs remain pending.

The evaluator seeds each batch with `sample_seed + batch_index`; matching sample indices across Equal and fixed-skew therefore share the same initial random inputs. Since no Inception feature cache is saved, a paired finite-sample bootstrap will require feature extraction from the existing PNGs after the queued evaluations finish. This would quantify sampling uncertainty for these fixed models only, not uncertainty across training seeds.

## Local-loss result (2026-10-26 22:28 HKT)

Local-loss FID-50K is `10.837487877482545`: `+0.1062737466` versus Equal and `+0.0889537645` versus fixed-skew. It used the locked `[19,000,18,900,18,900,18,900]` branch targets and the same 50K/50-step DDIM/sample-seed/reference-stat protocol; merge reconstruction error was `2.38e-7`. This weakens the case for the current held-out local-loss allocation rule on this trajectory. It does not rule out allocation methods generally, and the Fixed-skew/Equal `0.0173` difference remains too small to interpret without sampling uncertainty. Merge-aware is currently in its 50K sampling stage; its result is still needed before comparing all four arms.

The measured merge-aware continuation consumed `1,417.92` SM-active seconds; adding the pre-measured merge-aware signal (`3,907.89`) gives `5,325.81`, compared with common target B=`5,176.845`. The other arms realized `5,656.03` (Equal), `5,660.27` (fixed-skew), and `5,581.45` (local-loss) SM-active seconds. Compute is reasonably close but not exactly matched, and final claims should report these realized costs.

## Four-arm result and paired sample uncertainty (2026-10-27)

The complete seed-`20261031` results are:

| Arm | Branch updates | FID-50K | Difference vs Equal | Paired bootstrap 95% CI |
|---|---|---:|---:|---:|
| Equal | `[20,100,20,100,20,100,20,100]` | 10.731214 | — | — |
| Fixed-skew | `[18,500,20,100,21,800,20,100]` | 10.748534 | +0.017320 | [−0.005630, +0.040679] |
| Local-loss | `[19,000,18,900,18,900,18,900]` | 10.837488 | +0.106274 | [+0.069813, +0.142374] |
| Merge-aware | `[14,500,17,500,12,000,12,000]` | 10.799407 | +0.068193 | [+0.001587, +0.127454] |

The paired bootstrap used 1,000 resamples of the same image indices across arms, 50,000 samples per draw, and the same fixed CIFAR-10 reference statistics. The saved image banks share all 3,125 batch markers and per-batch RNG seeds. Features were extracted with the exact `pytorch-fid==0.3.0` implementation; recomputed point FIDs matched the recorded values to <`1e-11`. Intervals are nominal and unadjusted across the three Equal contrasts. They quantify sample-bank uncertainty for these fixed trained models only, not variability across training seeds or uncertainty in the reference stats.

**Scientific read:** Fixed-skew is not distinguishable from Equal at the 50K finite-sample level. Local-loss is clearly worse for this trajectory. Merge-aware is also worse in the conditional sample bootstrap, but its lower confidence bound is close to zero and the contrast is unadjusted. None of the three allocations improves on Equal here. This is negative evidence for the current allocation rules on one trajectory, not a general rejection of adaptive compute allocation: the experiment directory contains only this one training seed. Realized SM-active costs were Equal `5,656.03`, fixed-skew `5,660.27`, local-loss `5,581.45`, and merge-aware `5,325.81` seconds, so compute was close but not exactly matched. A second and third paired training seed are needed before making a method-level claim.

## Updated decision after the online allocation screen (2026-10-27)

For the user's request to verify MA-BA promptly and avoid repeating low-value runs, I stopped the planned second-seed replication before its utility probes. The completed 50K screen gives merge-aware `FID=10.799407` versus Equal `10.731214` (Δ `+0.068193`; paired image-index bootstrap 95% interval `[+0.001587,+0.127454]`). Local-loss was also worse (`+0.106274`), while fixed-skew was indistinguishable from Equal. The interval conditions on the trained models and does not estimate training-seed variability; the merge-aware arm also realized 5,325.81 versus Equal's 5,656.03 SM-active seconds, so the comparison is not exactly compute-matched.

Seed `20261032` had begun one branch under the duplicate replication plan. It was intentionally stopped at update 5,064 after a valid checkpoint-5,000 had been written; that checkpoint and full log are preserved, and no FID was computed for this partial seed. Stop cost was 1,475 wall seconds, 892.76 sampled process SM-active seconds, peak process memory 4,936 MiB. No other user process was touched.

**Decision:** pause this merge-aware allocation rule; do not launch more seeds for it in its current form. Its one complete online screen shows no quality improvement, and its signal cost (`3,907.89` SM-active seconds) consumes most of the nominal post-prefix budget. This rejects the tested implementation as a useful current allocator, not the broader possibility that allocation can help. Revisit only after developing a materially cheaper merged-quality signal and matching realized compute. The partial-run and stop record are in `runs/ma_ba_online_allocation_20261024/common_seed_20261032/research_decision.json`.
