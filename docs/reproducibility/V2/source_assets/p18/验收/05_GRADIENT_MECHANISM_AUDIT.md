# 05｜KD 梯度尺度与方向审计

**状态：PASS；完成 8/8 个固定 microbatch。** 使用 P11 初始 Student、四支冻结 P10 EMA experts、P17 实际输入构造方式和固定 λ=0.25；batch index `[0, 1, 2, 3, 100, 101, 102, 103]`。仅 `torch.autograd.grad`；没有创建 optimizer、没有 `.backward()`/`optimizer.step()`、Student/Teacher state digest 前后相同。

## Loss 尺度与梯度尺度

固定 microbatch 上，0.25×L_KD/L_noise 的平均数值比例为 0.1095%。真实加权梯度 norm 比例和方向为：

| 参数族 | mean ‖∇(0.25 L_KD)‖ / ‖∇L_noise‖ | 范围 | mean cosine(∇noise, ∇weighted KD) | cosine 范围 |
|---|---:|---:|---:|---:|
| 全部参数 | 4.9669% | 3.5354%–7.2639% | 0.2253 | 0.1171–0.4961 |
| 主干 | 4.3313% | 3.0504%–6.9892% | 0.2177 | 0.0863–0.4925 |
| Projection | 5.6997% | 3.7337%–7.5732% | 0.2333 | 0.0362–0.5008 |

所有 8 个 microbatch 的全局梯度 cosine 为正（0.1171–0.4961），表示在这些初始点和 minibatch 上 KD 梯度与 noise 梯度方向有部分正向对齐；不是强共线，也不是对全部训练轨迹的结论。Projection 平均相对 KD 梯度稍大于主干。逐 batch 的 loss、gradient norms、cosine、timestep 路由计数见 [gradient_probe.csv](../data/gradient_probe.csv)。

## 解释限制

这组探针显示 B 的 KD loss 数值比例很小（约 0.11%），但其加权梯度 norm 平均约为 noise 梯度的 5.0%；因此不能仅凭 KD loss 数值小就断言其优化影响可忽略。反过来，局部正 cosine 也不能证明 KD 造成或避免了 FID 退化。它只量化 P11 初始 Student 在 8 个固定 P17 microbatch 的局部梯度，不是全程梯度、跨随机种子分析或因果估计。

硬约束核验：`optimizer_created=false`、`optimizer_step_calls=0`。
