# P11 科研判断与下一步训练建议

## 结论摘要

目前最有证据的解释是两项因素共同作用：**EMA 这组专家的等权 Task Vector 总强度在 P50 下偏大；旧 P100 endpoint scheduler 的 `prev_timestep` 错位也足以改变 Raw/DeMe 的相对排序。** 两项解释都只适用于当前固定模型与训练轨迹，不能外推为所有 EMA 基座或 DeMe 实现的普遍规律。

**本轮不启动新的训练。** 四个 EMA 专家已经完成；强度消融只需重新合并既有 Checkpoint，而 P100 修正只改变评价器。当前没有证据要求重训 EMA 专家。下一阶段若只能选择一个训练对照，优先在 EMA 基座上做一个总预算匹配的普通全范围微调基线，回答 DeMe 的收益是否超过单纯继续训练；训练 seed 复现排在这个归因对照之后。

本轮只在授权 GPU `GPU-a413347d-e341-ea31-7b08-2edac0221c5b` 上生成/评估，没有训练模型。新增 15 组生成评价（11 组 4,992 张探索、4 组 50K 确认）的 JSON 累计记载约 `10.47 GPU-hours` 生成耗时和 `16.6 min` FID 特征/计算；分段 MSE 约 14 秒。完整单次资源记录见每项 `result.json` 与日志。

## 实验事实

### 合并强度

- P50 4,992 张独立探索中，`s=.5/.75` 均低于 Equal；预注册规则选择 `s=.5`。
- 独立于探索 bank 的 P50 50K 确认中，Raw/Equal/scale `.5` 分别为 `7.092783 / 6.673130 / 5.408983`。Scale `.5` 比 Raw 低 `1.683801`，比 Equal 低 `1.264148`；三者 3,125 个 batch 的初始噪声 hash 完全一致。
- P100 legacy 4,992 探索中，Raw/Equal/scale `.5`/scale `.75` 分别为 `9.205626 / 9.696591 / 8.900033 / 9.143389`。依据预注册规则选 `.75`。独立 50K 确认 Raw/Equal/scale `.75` 为 `4.393660 / 4.731531 / 4.264826`；scale `.75` 比 Raw 低 `0.128834`，比 Equal 低 `0.466705`，三个模型使用相同的 legacy P100 与 3,125-batch 初始噪声 bank。
- P100 corrected 的 4,992 探索中，Raw/Equal/scale `.75` 为 `10.429155 / 10.424215 / 9.593414`。只作同 bank 小样本方向信息；没有为 `.75` 增加 corrected 50K。
- non-EMA P5 中 scale `.75` 的 P50 50K FID 是 `9.151351`（Equal `9.640909`）；但 non-EMA 没有按本轮网格测试 `.5`，EMA 也未测试 `<.5`，因此不能由两个已测点确定哪种基座的最优合并幅度更小。

这些结果支持：对当前 EMA 专家与 P50，Equal 强度过大是可观察到的；但只凭一个 Checkpoint 集合，不能说 `.5` 是一般最优强度，也没有训练 seed 方差估计。

### P100 数学一致性

旧 `P100_legacy_endpoint` 的 100 个 timestep 中有 9 次 `prev_timestep` 与列表的下一项错开 1。最小修正版保留原 timestep 列表与其他 scheduler 设置，显式使用序列下一项。两者固定噪声 probe 的图像像素值有明显差异。

同一历史 50K 噪声 bank 下：

| 对照 | Raw | DeMe Equal | Equal − Raw |
|---|---:|---:|---:|
| P100 legacy | 4.393660 | 4.731531 | +0.337871（Equal 较差）|
| P100 corrected | 5.610439 | 5.444441 | −0.165998（Equal 点估计较好）|

相对效果改变 `−0.503869` 并发生排序反转。修正协议改变了绝对 FID，也改变旧协议下“EMA Equal 略差”的判断。Corrected 下的 Equal 优势幅度小，且这些 FID 是同一固定模型和噪声 bank 的点估计，不是训练种子不确定性。

### 参数变化与去噪行为

- EMA 四个专家相对基座的 Task Vector 范数为 `7.07%–7.48%`；non-EMA 为 `7.06%–7.55%`。平均合并位移约为 EMA `5.10%`、non-EMA `5.22%`。没有观察到 EMA 专家整体更新异常偏大。
- 所有全局 pairwise Task Vector cosine 均为正；EMA 与 non-EMA 数值相近。它们表示终态累计参数位移方向，不是同步训练梯度冲突，也不能单独解释 FID。
- 512 张 held-out test image（每个区间 128 张）的 noise-prediction MSE 中，EMA Raw、B0–B3、Equal、scale `.5` 的差异都很小；各分支没有稳定地在各自区间取得最低误差。每模型每区间的 SE 见 `../runs/heldout_noise_prediction_mse.json`；我们没有保存逐样本成对误差，因此不作 paired interval 声明。
- MSE 未显示明显的分段专门化收益，也未显示合并造成的大幅局部去噪损害；该指标不能替代 FID，不能解释 50K FID 的改善来源。

## 对三种解释的判定

| 解释 | P11 证据 | 判定 |
|---|---|---|
| EMA Equal 的总合并强度偏大 | P50 scale `.5` 的独立 50K 结果比 Equal 低 1.264 FID；P100 legacy scale `.75` 独立 50K 比 Equal 低 0.467 | 对当前专家、P50 与 P100 legacy 得到支持；对新种子和 corrected P100 的普遍性未知 |
| 旧 P100 采样实现放大 DeMe 的退步 | 修正 9 个错位后，Matched 50K 的 Equal−Raw 从 +0.338 变成 −0.166 | 已确认旧协议会改变该相对结论；不能把旧 P100 退步归因于 DeMe 本身 |
| EMA 专家方向不适合直接平均 | 更新幅度与 non-EMA 相近，余弦整体为正且相近 | 未发现明显 EMA 特异的整体参数冲突；功能层面的交互仍未知 |
| 分支专门化没有发生 | 512 张 held-out 图像上，各分支未在自身 timestep 区间稳定取得最低 MSE；均值变化小于单模型跨样本 SE | 当前 MSE 不支持“明显可观测的专门化”，但不排除更弱功能差异或其他数据分布上的特化 |

## 下一步是否训练

**当前无需再训四个专家。** 现有模型已足以确认固定权重下的强度效应，并排除了“必须先重训才能诊断”的说法。

如果课程/科研下一步需要一项训练对照，优先做**单模型 pooled-DeMe-objective 持续微调**，比直接先开第二个 DeMe seed 更能判断额外训练预算是否真的需要分解成四个专家：

1. **输入：** P10 同一 VainF EMA 基座；同样的完整 U-Net 与 9 层 Projection。
2. **对照：** 只训练一个共享 Student（完整 U-Net + 同样 9 层 Projection），从同一 EMA base 初始化；保留同一冻结 Teacher、Consistency Loss 和 DeMe 概率采样规则，但每次 optimizer update 从四个 timestep 区间等概率抽一个区间，单模型覆盖 pooled timestep 分布。总计 80K 有效更新、batch 64、同一 AdamW 与数据预处理；按 80K 总步数设置 cosine/warmup。该模型不拆专家、不做 Task Vector merge。
3. **评价：** 预先固定 P50 与 corrected P100；比较 Raw、单模型控制、DeMe Equal 与已确认的 P50 DeMe scale `.5`。所有模型用同一协议、50K 数量和 noise bank；不混算 legacy/corrected P100。
4. **问题：** 在近似匹配 pooled timestep 目标和总更新预算后，四专家分解与参数合并是否比一个共享模型更有价值？这比只比较 Raw 与 DeMe 更能排除“额外持续训练”解释。单模型的 optimizer/scheduler 轨迹无法与四个独立 optimizer 完全等价，应明确列为设计差异。对照完成后再决定是否值得做 DeMe 独立 seed。

该对照的计算成本仍是一条 80K 更新训练轨迹；如果课程预算不足，先保留现有结果，不以 5K FID 或参数余弦代替这个方法级对照。其结果只决定是否值得投入独立训练 seed；本轮不自动启动。

## 科研贡献边界

- 当前已建立一项可复核的**固定检查点诊断结果**：EMA P50 DeMe 的 Equal 强度可减半，FID 在同一 50K 噪声 bank 下改善；P100 的实现错位足以改变 Equal 相对 Raw 的排序。
- 手动选择全局 scale 属于合并超参数消融，不是新的 MA-BA 算法，也不足以单独构成方法贡献。
- 目前没有跨 seed 的缩放稳定性、没有普通持续微调控制，也没有证明由 EMA averaging 本身导致收益差异。因此不能宣称建立了普适的基座敏感性规律或新的 DeMe 方法。

## 证据与原始产物

- scale 探索与 50K 候选：`../runs/evaluations/`；P50 与 P100 legacy 噪声配对核验分别见 `../evidence/scale_confirm_p50_noise_bank_match.json`、`../evidence/scale_confirm_p100_legacy_noise_bank_match.json`，详见 [`01_EMA_MERGE_SCALE_DIAGNOSIS.md`](01_EMA_MERGE_SCALE_DIAGNOSIS.md)。
- corrected/legacy P100 配对样本与转换审计：`../runs/sampler_probe.json`、`../evidence/p100_corrected_50k_matched_summary.json`。
- Task Vector 分析：`../runs/task_vector_diagnostics.json`。
- 分段 MSE：`../runs/heldout_noise_prediction_mse.json`。
- 每项结果 JSON 保存脚本与模型 SHA256、样本数量、noise hash、reference、运行时间和授权 GPU UUID。
