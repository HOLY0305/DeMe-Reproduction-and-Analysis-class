# TEG-MD 方法定义与执行情况

## 预注册方法

TEG-MD 以 P11 EMA DeMe s=0.5 为 Student，以同一 P10 VainF EMA 训练轨迹中四支冻结的 20K timestep experts 为 Teacher。先在独立固定 test 子集按 bin 诊断 Teacher 的 epsilon MSE 与 Student 的 MSE、预测分歧；以预注册规则冻结 active bins。若 gate 通过，普通继续微调 A 使用 `L_A=L_noise`；蒸馏 B 使用：

`L_B = L_noise + 0.25 * L_expertKD`

其中 KD 只由 timestep 所属的、已冻结 active bin 的专属 Teacher 提供；按 batch 总样本数归一化，不按 active 数量重标。A/B 应从相同 Student 独立初始化，采用完全配对的 train image、timestep、epsilon 输入流，各完成 2,000 optimizer updates。

## 本轮实际执行

实际执行到固定 gate 为止。四个 Student/Teacher 对照 bin 的 forward、数据生成和 gate 计算由 [`code/run_gate_diagnostic.py`](code/run_gate_diagnostic.py) 完成；其 SHA256 为 `0abc9e017de5894d64124aecf5222f36248de87f2cb523f3a1a4fd44fe99f2e3`。Gate FAIL 后没有进入训练实现预检，因此本轮没有实现或运行 A/B 的损失计算图、梯度审计、paired train event stream、训练 checkpoint 或 FID wrapper。

本轮机制结果支持 B3 上存在局部 Teacher epsilon-MSE 优势；固定 gate 没有支持至少两个 timestep 区间都具备预设优势。epsilon-MSE 诊断不是 FID，也不预测训练后的生成质量。

## 科研表述边界

DeMe 原始方法已使用 Teacher Consistency Loss；模型合并后再蒸馏也有先行工作。P16 的具体假设是“按 timestep 区间门控的专家指导合并后单模型蒸馏”。本轮 gate 未通过，没有训练型结果，不能报告蒸馏增益、统计显著性或文献首创。
