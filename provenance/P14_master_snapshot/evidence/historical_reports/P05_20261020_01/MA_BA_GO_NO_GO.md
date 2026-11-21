# MA-BA Go / No-Go

## 决定

**NOVELTY_UNRESOLVED — 不作为已确立创新或投稿贡献；暂时保留为可证伪的内部假说。** 是否进入低成本假设实验由主管在 P0.5 独立验收后决定。本轮没有进行训练。

## 可形式化的研究问题

给定 K 个 DeMe 分支、共享初始化 θ₀、训练预算 B，以及固定的数据与扩散设置。令第 i 个分支消耗 bᵢ 个 optimizer updates 后的 task vector 为 τᵢ(bᵢ)=θᵢ(bᵢ)−θ₀。固定 merge operator 与已在校准集选择并冻结的 merge coefficients，融合模型为 M(b,w)=θ₀+Σᵢwᵢτᵢ(bᵢ)。预算必须以真实 GPU seconds 为主核算，更新数为辅：ΣᵢCᵢ(bᵢ)+C_calibration+C_merge-search≤B，且 lᵢ≤bᵢ≤uᵢ，Σᵢlᵢ≤预算可行。

在独立校准图像与固定噪声 seed 上定义 U(M)=-KID 或 -FID_cal。追加 δᵢ 步的候选边际效用率为：

Δ̂ᵢ(δᵢ|b)= [U(M(b+δᵢeᵢ,w))−U(M(b,w))] / Cᵢ(δᵢ)。

该量会随全体分支预算、merge weights 和随机采样改变；不能默认各支收益可分解或静态。候选调度器可用校准样本 bootstrap/seed 重复估计 μᵢ 与不确定度，给每支设置上/下界；每轮给最大 UCBᵢ 追加一个固定训练 chunk。停止条件为剩余预算耗尽，或所有候选收益上界≤0，或预估收益小于再次合并评测的真实成本。任何 final test FID 不得参与分配或停止。

这只是一个可试验定义，不是有效算法，也没有证明优于 Hyperband/ASHA 或简单逐支启发式。若每轮都重算多支融合样本，评估成本可能吞掉训练节省；因此应将校准时间、模型 merge 时间、生成时间和储存读取一并计入 B。

## 去噪损失与 FID/KID 的必要验证

分别收集每支的 held-out denoising MSE、合并模型的校准 KID/FID 和独立 final 50K FID/KID。先在不用于选参的 pilot checkpoint 上计算按分支、时间段、seed 的 Pearson/Spearman 相关、rank consistency 与 bootstrap CI；检查相邻 checkpoint gain 的预测能力、校准开销和不同 sampler/噪声日程下的稳定性。只有当信号在至少两个独立生成设置中可重复预测合并质量，且校准成本低于由其带来的实测节省，才值得继续。

不应把少数生成图像上的 FID 当真值；KID 可以作为探索指标，但需报告其方差。最终评价使用与 DeMe 相同的采样协议并对齐生成样本数量；校准集和 final set 独立，禁止反复查看 final 指标调阈值。

## Go 条件

- 能在主管授权的最小 pilot 中复现 DeMe 的四分支核心机制，并得到严格的模型、数据、随机 seed 和计算计量记录。
- 分支局部 loss 对合并质量增益的预测关系被实测；若不成立，采用直接 merged calibration 或停止 MA-BA。
- MA-BA 在固定实测 GPU 时间和固定 optimizer-update 两类比较中，均报告效益；与 equal DeMe、full-timestep FT、local-loss allocation、random allocation、Hyperband/ASHA 风格 baseline 和 oracle 上界比较。
- 结果至少覆盖两种生成设置、目标三 seed；校准成本计入预算；分配方法有不确定性处理和可复现 pseudo-code。
- 收益在去除 calibration signal、改变预算与 2/4 支配置时保留，或清晰解释边界。

## No-Go / Stop 条件

以下任一成立就停止“新算法”叙事：MSE 不预测 merged KID/FID；merged metric 噪声大于分支差异；local-loss、random 或标准 Hyperband 与 MA-BA 持平；校准/merge-sample 成本抵消训练节省；预算建议随 seed 大幅变化；只在单一设置或一个 checkpoint 有改善；或方法只是给成熟调度器换指标。可保留负结果和诊断记录，不包装为新颖贡献。

## 会议定位

ICIP 2027 是当前可评估的 CCF C 类 Regular Conference Paper 目标，不代表适合度或录用。CCF 第七版类别说明将 Full/Regular 与 short/workshop 区分；IEEE SPS 当前公布的 ICIP 2027 paper deadline 为 2027-03-31，官网会议日期为 2027-11-29 至 12-03。届时仍需核对最新征稿、长度、原创性政策和作者确认。[CCF 官方目录说明](https://www.ccf.org.cn/Academic_Evaluation/By_category/) · [CCF 图形学/多媒体列表](https://www.ccf.org.cn/Academic_Evaluation/CGAndMT) · [IEEE SPS deadline](https://signalprocessingsociety.org/event-names/icip) · [ICIP 2027 paper options](https://2027.ieeeicip.org/publishing-paper-presentation-options/)。
