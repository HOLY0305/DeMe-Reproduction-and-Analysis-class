# P13 L2-SP-DeMe：方法与实现

## 固定方法

P13 在 P10 Full DeMe 的两个原损失上加入一个固定的基座锚定项：

\[
L_{total}=L_{noise}+L_{consistency}+L_{anchor},\qquad
L_{anchor}=\frac{1}{2}\lambda\sum_{j\in\text{trainable Student}}(\theta_j-\theta_{0,j})^2,
\quad\lambda=10^{-6}.
\]

这里不按参数个数归一化。其对每个 Student 参数的梯度为 `lambda * (theta - theta0)`。AdamW 原有 `weight_decay=1e-6` 保留；它与 L2-SP 是两项不同机制，不互相替代。

## 锚定对象与参考值

- 初始化基座是 P10 固定的 VainF EMA，权重 SHA256：`7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`。
- Student 是完整 CIFAR U-Net 加 9 层 Channel-wise Projection，共 `36,237,827` 个参数、337 个参数张量，全部参与优化和锚定。
- Projection 的参考值是在 `model.add_adapters()` 后，从 Student 实际 identity initialization 复制的参数；没有假设预训练权重原本含 Projection。
- Teacher 单独加载同一基座并冻结。锚定字典只从 Student `named_parameters()` 中 `requires_grad=True` 的参数产生，因此不包含 Teacher、EMA shadow 或 optimizer state。
- 锚定参考保存在每个 branch 输出目录的 `anchor_reference.pt` 与 `anchor_reference.json`。恢复训练时检查 lambda、参数名称、形状、dtype 和参考权重逻辑 hash；不会从恢复后的 Student 重新取参考值。

## 源码改动

原训练器保持不变：[`P10 train_unconditional_deme_full.py`](../../DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py)，当时记录的 SHA256 为 `33cb0ae2a5a0279bb2ed215621a3facc9d2b666b4a48fd58dc4aa63ed607faed`。P13 使用独立 overlay [`train_l2sp_deme.py`](../scripts/train_l2sp_deme.py)：

1. `--anchor_lambda` 参数及正值校验（约第 382–396 行）。
2. `load_or_create_anchor_reference` 在 Student 已插入 Projection、优化器创建前捕获并持久化参考参数（约第 432 行起）。
3. `anchor_reference_vector` 按 Student 可训练参数顺序构造，并验证初始 Student 与参考参数距离为零（约第 803 行起）。
4. 每次 microbatch 计算全参数平方差总和，形成 `0.5 * lambda * sum_sq`，加入原 `loss + kd_loss` 后调用 `accelerator.backward(total_loss)`（约第 1086–1094 行）。无均值、无逐层系数。
5. 更新日志另记 squared distance、加权 anchor loss、解析的 anchor gradient L2 与总 loss（约第 1140 行）。EMA 仍按 P10 方式维护在线 Student 的 shadow 参数，正式评估读取最终 EMA expert，再执行固定 Task Vector 合并。

正式训练除该项外沿用 P10 的数据、seed `20261028`、B0–B3 区间、有效 batch 名义配置 16×4、FP32、AdamW、LR、cosine/warmup、Teacher consistency 与 timestep global ratio。预检额外使用 `--lr_total_steps=200` 固定两阶段 scheduler horizon，以便 checkpoint-100 恢复到 200 时不改变 scheduler 定义；正式训练不传此参数，每支 scheduler horizon 仍为 20K。

## 200-update B0 预检

预检不是 FID 试验。实际运行 100 updates，保存 checkpoint-100；随后载入该 checkpoint，继续到 update 200。固定 lambda 下，Student 初始平方距离与 anchor loss 都是 0；恢复后锚定项和解析梯度范数为正、loss 有限。第 200 步 noise loss 为 `0.02236172`，anchor loss 为 `5.2556e-6`，anchor gradient L2 为 `3.2421e-6`（anchor/noise loss 比约 `2.35e-4`）。因此项确实进入计算图与反向传播；这只是实现和数值检查，不证明长期 FID 收益。结果见 [`preflight_result.json`](../runs/preflight_b0/preflight_result.json) 和 phase logs。

## 创新性边界

L2-SP 是已有正则化方法。本轮是将其固定形式组合到 DeMe 专家训练中的训练阶段适配实验；不能把“L2-SP-DeMe”命名本身说成原创算法。正式结果显示 Task Vector 范数缩小约 71%–81%，但 P50 Equal/scale0.5 FID 分别为 `6.958768`/`5.840133`，corrected P100 Equal 为 `5.714433`；均未超过同系数原 DeMe。该结果不支持 λ=`1e-6` 在当前设置下改善生成质量。不追加 lambda 搜索或新算法训练。
