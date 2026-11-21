# P17 执行与验收清单（Luna 必须填写真实结果）

## 资产与模型
- [x] 在 P17 开始前复制并 SHA256 冻结预注册 JSON。
- [x] P11 Student 的原始路径/SHA256 与 `49c48057…3d5ad2c2` 完全一致。
- [x] 四 P10 EMA Teacher 的原始路径/SHA256/20K 完成状态核对通过。
- [x] Teacher strict load + 9 Projection + epsilon `.sample` 前向 + 冻结通过。
- [x] A/B Student 初始 state digest 和固定输入 forward 完全一致。
- [x] 没有用 P16 `active_bins=[3]` 过滤本轮教师；四区间全部启用。

## 训练实现
- [x] CIFAR-10 train 与原 P10 归一化一致，P16 的 test 图像没有用于训练。
- [x] 编写输入流生成器并冻结流身份，A/B 每个实际输入事件 SHA 匹配。
- [x] [0,249,250,499,500,749,750,999] 教师路由边界正确。
- [x] B 的 `L_noise + 0.25*L_KD` 计算逐样本/逐 batch reduction 正确。
- [x] `lambda=0` 的梯度 smoke test 与 A 一致；B Teacher 无梯度，Student 主干/Projection 有梯度。
- [x] 已进行 worst-case B GPU 显存预检，并在正式 A/B 之前固定共同 microbatch/accumulation。
- [x] A/B 各完成恰好 2000 次 optimizer update；无隐藏继续训练、中途 FID、选择模型。
- [x] 最终 Student 为两个**单模型**，无 Teacher 依赖，权重 SHA 可读。

## FID 与结论
- [x] A/B 各生成 50000 张 P50 图，均有真实 `result.json`。
- [x] A/B 与历史 P11 scale0.5 初始噪声 bank 3125/3125 精确一致。
- [x] FID reference、pytorch-fid 版本、scheduler/sampler 一致。
- [x] 同时报告历史基准、FID_A、FID_B 及三个有符号差值。
- [x] 若 B 微小胜出，不称“统计显著”，不宣称首次把 KD 加到 DeMe。
- [x] ZIP 中保留训练/评估命令、sha、配置、日志、证据登记；大型 checkpoint 和图片只以 Linux 路径记录。
- [x] P10–P16 原归档均未修改，P17 完成后停止、不自动开展 P18。

## 结束填写
- Stage 0/1：**PASS**
- A 2000 updates：**COMPLETE**（566.96 s）
- B 2000 updates：**COMPLETE**（1229.03 s）
- FID_A：**8.250585481489**
- FID_B：**8.099118476988**
- Baseline FID：`5.4089827665`
- `FID_B-FID_A`：**-0.151467004501**
- `FID_B-5.4089827665`：**+2.690135710488**
- 最终 ZIP SHA256：**见 ZIP 同名 `.sha256` sidecar**


## 最终判定

蒸馏 B 同时优于普通微调 A 与原始 DeMe s=0.5：**False**。B−A=-0.151467004501；B−历史基线=+2.690135710488。最终 ZIP SHA256 见同目录 `.zip.sha256` sidecar。
