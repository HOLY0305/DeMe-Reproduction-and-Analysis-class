# 06｜根因判断与局限

## 已验证技术事实

1. P11 s=0.5、P17 A、P17 B、P10 base 和四支 P10 EMA expert 的权重身份 SHA 与预注册匹配；P11/A/B 均成功前向并具有一致的 337 state tensors、9 个 Projection。
2. P17 A/B 各有完整 2,000 optimizer updates 和 8,000 条逐条相同的 paired training event；共同初始化 state digest=`e9813c5e8519de754b6a29156f65e4f5442b3afe854974908b425809ef74cca9`。最终评估对象是 raw Student，P17 没有 EMA shadow。
3. P11 loader 与 P17 wrapper 的固定 epsilon 输出逐元素相同；两个 P50 噪声 batch 与历史 P11 图像逐像素相同，scheduler、50 个 timestep、eta、FID reference 和 3,125 噪声 hash bank 对齐。评价路径技术错误未被发现（PASS）。
4. 历史 FID：P11=5.408982766483；A=8.250585481489（Δ=+2.841602715006）；B=8.099118476988（Δ=+2.690135710505）；B−A=-0.151467004501。B 相对 A 有小幅减损，但两者都退化。
5. Held-out 同输入探针检测到 epsilon 行为发生改变；各 bin 差异方向不同，等权全局 MSE 仅 P11=0.029188418020、A=0.029187515368、B=0.029180392571。A/B 并未在该全局单步误差度量上退化。
6. λ=0.25 的 KD 在固定微批上的真实加权梯度已量化：总梯度 norm ratio mean=4.9669%，方向在样本上部分正对齐；梯度数据只来自 P11 初始化的 8 个 microbatch。

## 有证据支持的可能机制（仍是嫌疑）

- P17 两组共同移除了 P10 的 EMA 权重 endpoint；P17 直接评价 raw Student。EMA 平滑可能影响更新噪声与评价权重，但当前没有 P17 raw/EMA 同轨迹 P50 对照。
- P17 A 不再有冻结 base Teacher consistency；B 改成 0.25×四专家输出 KD，Teacher 类型和强度均与 P10 不同。B 的固定输入局部 KD 梯度约为 noise 梯度的 5%，可影响训练，但不能解释 A 的共同退化。
- timestep 分布由 P10 的 40% global + local 专家区间且批内互补配对，变为 P17 全局独立均匀抽样。固定 held-out 中 A/B 的低 timestep 区间误差上升、其余区间下降，说明区间行为可能与目标分布有关；这不是 timestep 分布造成 FID 变化的因果证明。
- P10 在每次更新前 clip global grad norm=1.0，P17 没有 clipping；P10/P17 的学习率、warmup、起点、训练预算也不同。P17 update log 不记录 gradient_norm，缺少能量化其作用的轨迹证据。
- A/B 的 P11→权重相对 L2 变化约 0.32%，但它们的 FID 明显变差；小参数位移并不能排除多步采样轨迹对分布质量的敏感性。

## 尚未通过受控实验确定的因果关系

| Taskbook 判定标签 | 状态 | 证据含义 |
|---|---|---|
| `TECHNICAL_MISMATCH_CONFIRMED` | 未确认 | P11/P17 固定模型前向、scheduler、noise bank 和图像 PASS 一致。 |
| `DENOISING_REGRESSION_OBSERVED` | 局部观察到 | 低-t 区间误差上升，但全局等权四-bin MSE 略低且 bootstrap CI 跨 0；不应描述成整体 MSE 退化。 |
| `COMMON_TRAINING_DIFFERENCES_IDENTIFIED` | 已确认 | P10/P17 的 EMA、Teacher consistency、timestep、clipping、起点、LR、预算和 endpoint 等多项不同。 |
| `KD_GRADIENT_EFFECT_QUANTIFIED` | 已完成 | 仅 P11 初始化的八个固定 minibatch 局部梯度。 |
| `CAUSAL_ROOT_CAUSE_UNRESOLVED` | 是 | 没有控制单项机制并完成同协议 P50 FID 的实验。 |

无法从现有 P10/P11/P17 结果唯一判定 EMA endpoint、base consistency、timestep 抽样、gradient clipping、LR、训练预算、P11 合并起点或相互作用中哪一项导致 FID 从 5.408983 升到 8.25/8.10。P17 A/B 只隔离了固定 2,000-update P17 轨迹中增加专家 KD 的差异；它们共享所有共同机制变化。

## 最小下一步受控验证建议（本轮未执行）

优先检验 EMA endpoint：从同一 P11 checkpoint 重放 P17-A 的固定输入事件、noise、seed、optimizer 和 2,000-update 配置，仅额外维护 EMA shadow（不改变梯度或 optimizer 更新）；在同一轨迹保留 raw 与 EMA 两个 endpoint，并按完全相同 P50/reference/noise bank 分别评估。这样能在配对轨迹中测试 EMA 权重是否改变最终 FID。若 EMA 单因素不足以恢复基线，再按单因素顺序测试 P10 consistency、timestep 采样、clip；每轮只改变一项。任何训练和新 FID 均需另行批准/注册。

该建议只测试 EMA endpoint 的边际作用；即使有改善也不能断言它是唯一原因，仍需后续单因素对照或小型因子设计评估交互。P18 已停止，没有自动启动 P19。
