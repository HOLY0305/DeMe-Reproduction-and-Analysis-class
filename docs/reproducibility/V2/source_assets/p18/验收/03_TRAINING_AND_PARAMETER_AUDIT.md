# 03｜训练轨迹与参数位移审计

P17 A/B 原始更新日志均有连续 2,000 条有限 loss/LR 记录；A/B 共用 8,000 个训练输入事件、初始 Student 和优化配置。日志没有 `gradient_norm`，不能用 loss 估算梯度范数，也不能证明某一步实际被 clip。

## Loss 轨迹摘要

| Variant | Updates | noise MSE | KD MSE | total loss | 0.25×KD/noise | LR max/update | LR final |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2,000 | 0.027363633597269656 (last 100; first 100 0.029005750314099715) | 0.0 | 0.027363633597269656 | 0.0 | 2e-05/101 | 1.36698091e-11 |
| B | 2,000 | 0.02736098949215375 (last 100; first 100 0.02900453345384449) | 0.00011489520416034793 | 0.02738971322774887 | 0.0010958400005622753 | 2e-05/101 | 1.36698091e-11 |

每个窗口的 min/mean/max、KD/noise 数值比及 LR 统计见 [update_window_summary.csv](../data/update_window_summary.csv)。A 的 KD 项为 0；B 的 `0.25×KD/noise` 约为 0.1% 量级，这是损失尺度比例，不是梯度比例。梯度比例在报告 05 实测。两条余弦 schedule 都在第 101 次更新到峰值，终点接近 0。

## P11→A/B 权重变化

| Endpoint | All param ΔL2 | Relative ΔL2 | Max abs Δ | Cosine to P11 | Backbone relative ΔL2 | Projection relative ΔL2 | Non-parameter changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 3.094807 | 0.327001% | 0.00561196 | 0.999994654 | 0.325033% | 0.823412% | 0 |
| B | 3.065763 | 0.323932% | 0.00549001 | 0.999994754 | 0.321996% | 0.813188% | 0 |

三模型均为 36,237,827 参数；337 state tensor 的 key/shape/dtype 一致。没有发现 P11→A/B 的非参数 buffer 改变或 NaN/Inf。相对全量 L2 位移约 0.32%；Projection 位移约 0.81–0.82%。小参数位移不意味着生成指标必然稳定。

### 参数 delta 最大的模块

模块按绝对 delta L2 降序；全部模块的 delta L2、相对 L2、最大绝对值与 P11 cosine 在 [module_delta.csv](../data/module_delta.csv)。

**A 前 5：**

| Module | Family | ΔL2 | Relative ΔL2 | Max abs Δ | Cosine |
|---|---|---:|---:|---:|---:|
| `up_blocks.1.resnets.0.conv1` | backbone | 0.608993 | 0.341935% | 0.00370754 | 0.577369979 |
| `up_blocks.1.resnets.1.conv1` | backbone | 0.605716 | 0.330159% | 0.00305326 | 0.577368799 |
| `up_blocks.0.resnets.2.conv1` | backbone | 0.601557 | 0.333781% | 0.00548317 | 0.577361626 |
| `up_blocks.0.resnets.0.conv1` | backbone | 0.599239 | 0.364258% | 0.00478519 | 0.577374176 |
| `up_blocks.0.resnets.1.conv1` | backbone | 0.595395 | 0.342453% | 0.00512548 | 0.577366516 |

**B 前 5：**

| Module | Family | ΔL2 | Relative ΔL2 | Max abs Δ | Cosine |
|---|---|---:|---:|---:|---:|
| `up_blocks.1.resnets.0.conv1` | backbone | 0.605614 | 0.340039% | 0.00359213 | 0.577370639 |
| `up_blocks.1.resnets.1.conv1` | backbone | 0.602421 | 0.328363% | 0.00298708 | 0.577369568 |
| `up_blocks.0.resnets.2.conv1` | backbone | 0.599455 | 0.332615% | 0.00537777 | 0.577361947 |
| `up_blocks.0.resnets.0.conv1` | backbone | 0.593812 | 0.360959% | 0.00455628 | 0.577374099 |
| `up_blocks.0.resnets.1.conv1` | backbone | 0.592088 | 0.340552% | 0.00495176 | 0.577366671 |

## FID 对照边界

P11 的 5.408982766483007 与 P17 A/B 的 8.250585481488883 / 8.099118476987769 来自已存在的正式 P50 记录。A、B 都比 P11 高；B−A=−0.1514670045011144。日志和参数变化只能描述训练发生了什么，无法从 2 条轨迹单独识别导致 FID 退化的因素。
