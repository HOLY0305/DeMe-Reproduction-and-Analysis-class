# 固定训练方法与实现

唯一执行配置是 ZIP 中不可变的 `P17_PREREGISTRATION.json`，SHA256：`e0dd3aec53662d430ee2a8c5cbdb4be9af5d40ddc461e26e0f9ce2b0d1bcb4d4`。A/B 都从 P11 s=0.5 原始完整 U-Net 初始化，所有 U-Net 与 9 个 Projection 参数训练。两组共用 CIFAR-10 train 索引、timestep、epsilon、noise scheduler、optimizer 与 LR schedule。

- 2,000 optimizer updates；每步 4×16 microbatch，effective batch=64；合计每组 128,000 样本调用。
- AdamW `lr=2e-5, betas=(0.95,0.999), eps=1e-8, weight_decay=1e-6`；cosine scheduler，warmup 100，total 2,000。
- FP32；seed `20261118`；不使用 EMA shadow、不做 gradient clipping。
- A：`L_noise`；B：`L_noise + 0.25 × L_KD`，Teacher 输出由四个固定半开区间 `[0,250)`, `[250,500)`, `[500,750)`, `[750,1000)` 路由。KD 按样本先对 C/H/W 均值、再 batch mean。
- 输入事件独立由 CPU Generator 冻结：index seed 20261121；第 k 个 microbatch timestep seed `20261122+k`、epsilon seed `20261123+k`。

实际运行脚本和 SHA 见 `code/`；P11/P15 历史 sampler/trainer/FID helper 源码快照也一并附入，完整大模型和 50K 图像只留 Linux 路径与 SHA。
