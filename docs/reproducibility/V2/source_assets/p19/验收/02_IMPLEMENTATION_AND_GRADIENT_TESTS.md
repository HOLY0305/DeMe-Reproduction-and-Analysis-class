# 实现、损失与梯度测试

损失采用每样本 CHW 均值再 batch 均值：`L_noise=MSE(eps_student, eps)`；`L_base=MSE(eps_student, eps_base)`；`L_exp=MSE(eps_student, eps_routed)`。A=`L_noise+L_base`；B=`L_noise+L_base+0.25 L_exp`。所有 Teacher 冻结、eval、no-grad。

路由边界核对 `[0,249]→B0`、`[250,499]→B1`、`[500,749]→B2`、`[750,999]→B3`。在同一固定输入上，A 与 B(λ=0) 的 loss 差 `0`、全部可训练参数最大梯度差 `1.55705493e-09`，容差均为 `1e-6`。正常 λ=0.25 的 KD 梯度有限且非零；Teacher 无梯度且前后 state digest 未变。

P10 EMA step-0 shadow 与 Student 相同；A/B 每次成功 optimizer 更新后各执行一次相同 EMA。两组 final EMA copy-to 完整状态一致。EMA 与资源 smoke 的详细记录见 `runs/preflight/smoke.json`、各 `training_summary.json`。
