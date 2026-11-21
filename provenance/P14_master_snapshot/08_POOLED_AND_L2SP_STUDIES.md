# P12 Pooled控制与P13 L2-SP-DeMe

## P12：共享Student 80K

### 研究问题和实现

以同一VainF EMA base、同一CIFAR train数据、DeMe噪声MSE+冻结Teacher consistency目标，训练一个全范围共享Student 80,000有效updates，检查四个专家分支训练和Task Vector merge是否在这条预算近似匹配的轨迹上有额外价值。Student为36,237,827参数（含9 Projection），FP32、micro16×accum4、AdamW、LR2e-4、单条80K cosine+500 warmup；Teacher从同EMA base初始化冻结。每microbatch先均匀抽一个四分位区间，再以p=.4走global，.6走选中local，实际覆盖四区间。

### 实际结果

Pooled80K训练完成，seed20261110，real 34,089.30s约9h28m，最终EMA checkpoint SHA `becf1dd5774a99fa039132067f6f546ed38473e5ef752b066eb5cdcb1ae94dfa`。P50 FID-50K8.031946；corrected P100 FID-50K6.798355。噪声bank与对应Raw/DeMe锚点每项3125/3125 batch hash一致，reference相同。

同协议结果：P50 Pooled比Raw7.092783差0.939163、比DeMe Equal6.673130差1.358816；corrected P100比Raw5.610439差1.187916、比Equal5.444441差1.353914。对已筛选的DeMe scale.5 P50 5.408983差2.622964，但scale.5不是“只改变专家化”的固定对照。

### 公平性限制

总optimizer update名义量、目标、数据和effective batch目标匹配；但Pooled是一条连续80K scheduler与一套AdamW moments，DeMe是四条各20K scheduler与四套moments。DataLoader每epoch3125 microbatches不能被4整除；Pooled日志显示102个epoch尾部update只累积1 microbatch，effective batch不总是64。单一训练seed不估计方法随机性。因此结果支持“这一次DeMe Equal优于这条Pooled轨迹”，不代表所有共享训练都弱。

## P13：固定L2-SP-DeMe训练组合

### 方法进入训练的证据

在DeMe原始`noise loss + consistency loss`上增加：

`L_anchor = 0.5 × 1e-6 × Σ_j ||theta_j - theta0_j||²`

不按参数个数归一化；对整个Student U-Net+9 Projection锚定到训练开始的实际Student参数。Teacher、EMA shadow、optimizer state排除。原AdamW wd1e-6保留。预检B0实跑200 updates、checkpoint后恢复，初值anchor为0、更新后anchor与梯度非零且loss有限，证明该项参与了训练；不是质量验证。

四支从同一个P10 VainF EMA base独立初始化，各20K，总80K；seed20261028。四个Task Vector范数降到P10原专家约29.35%、23.81%、19.38%、19.28%，即参数偏移显著收缩。

### 固定FID结果

|方法|协议|FID50K|相同系数原DeMe|差值（P13−原DeMe）|
|---|---|---:|---:|---:|
|L2-SP Equal|P50|6.958768|6.673130|+0.285638|
|L2-SP scale.5|P50|5.840133|5.408983|+0.431150|
|L2-SP Equal|P100 corrected|5.714433|5.444441|+0.269992|

以上三项噪声hash均与指定历史锚点逐batch一致。P13 Equal在P50略优于Raw7.092783，但P100 corrected略差于Raw5.610439；未超过相同系数原DeMe，P50 scale.5也未超过当前最佳5.408983。训练过程、loss、模型hash、显存限制和真实耗时见P13原始验收文档副本及run records。

### 科学解释边界

P13证明固定λ在本次训练确实约束了Task Vector，但参数偏移更小没有转化成更好的FID。不能据此宣布所有L2-SP参数无效，也不能把“L2-SP+DeMe”作为已经验证成功的原创方法。它是已有正则化与DeMe的组合实验及一个可报告的负结果；不追加λ搜索或新训练。
