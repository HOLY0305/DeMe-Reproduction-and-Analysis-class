# P9：公开 EMA 100-step DDIM FID-50K 结果

## 结果

使用 P8 已有 VainF EMA checkpoint、与 P8 完全相同的 50,000 份初始 Gaussian noise bank，以及 VainF 2023-09 公开 `uniform`/endpoint 100-step DDIM 路径，本地得到：

**FID-50K = 4.3936600076**

该值比 Discussion #10 公开报告的“FID=4.5”低约 **0.10634**，属于很接近的协议复核。它不是对历史作者运行环境逐字节复现：论坛没有公开历史完整 command、reference statistics 文件 hash 或该次运行日志；P9 使用配对噪声规则，而公开 launcher 默认 seed 0、batch 128。

| 模型/运行 | 采样协议 | N | FID-50K | 备注 |
|---|---|---:|---:|---|
| Google Hub non-EMA | 本地 leading DDIM-50 | 50,000 | 13.363528 | P7 已有结果 |
| VainF EMA | 本地 leading DDIM-50 | 50,000 | 7.092783 | P8 已有结果 |
| VainF EMA | VainF public uniform endpoint DDIM-100 | 50,000 | **4.393660** | P9 本次结果 |
| HF Discussion #10 公开账号评论 | 100-step DDIM | 50,000（评论称） | ≈4.5 | 来源声明；历史 stats/hash 未公开 |
| DeMe Table 1 cited raw DDPM | 论文主 DDPM 协议概述为 50-step DDIM | 50,000 | 4.42 | 论文 Table 1 的 Before-finetuning [15] |

P9 与 P8 EMA-50 的 FID 差为 **−2.6991234675**。这是固定 checkpoint 和完全配对的初始噪声下，改变采样 timetable 后观察到的差异。P8 用 leading 50-step `[980,960,…,0]`；P9 用 VainF endpoint 100-step 列表。差异不能进一步解释成“只由多了 50 步导致”，因为起始 timestep 和所有列表间距也变了，且公开 `step()` 的 `prev_timestep` 对 endpoint 100-step 有 9 处错位。

P7 non-EMA 13.363528 与 P9 EMA100 4.393660 的差为 −8.9698676621。沿已有实验链看，Hub non-EMA→VainF EMA-50 的点差为 −6.2707441946，固定 EMA-50→VainF EMA-100 的点差为 −2.6991234675；二者数值上覆盖了本地 raw 与论文 4.42 之间的大部分差距。但前一个对比是两个公开 checkpoint 导出文件的变化，不是已证明同一训练权重的“EMA-only”干预；这个数值分解不等于对历史论文实验的因果归因。

## 配对和数值核查

- P8、P9 都有 3,125 个 batch，每批 16 张，noise tensor shape `[16,3,32,32]`。
- P9 与 P8 的每批初始噪声 SHA256 **3,125/3,125 全部相同，0 个不匹配**。完整比较摘要：`evidence/noise_bank_comparison.json`；逐批 hash 留在 P8 和 P9 两份结果 JSON。
- 在单批 16 张的 smoke 中，本地 P06 `DDIMPipeline` 和复现 VainF 公开循环的 wrapper 输出逐像素完全一致（RGB uint8 最大差 0）；首批噪声 hash 也与 P8 一致。见 `evidence/smoke_result.json`。
- 正式样本目录正好有 50,000 张 PNG：`deliverables/DEME_EMA_100STEP_REPRO_20261108/runs/public_ema_ddim100_paired_50k/samples/process_0/`。
- FID reference 为 CIFAR-10 train 50K stats，SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。评估用 `pytorch-fid==0.3.0`、InceptionV3 pool3 2048D，与 P8 EMA-50 保持相同。

## 实际采样配置

- Checkpoint：VainF/Diff-Pruning `v0.0.1` EMA export；沿用 P8 SHA256 `6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3`；压缩包 SHA256 `f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3`。本轮没有重算这些 hash。
- Scheduler 从 EMA bundle 的 `scheduler/` 读取：linear beta 0.0001→0.02、1,000 train steps、epsilon prediction、`clip_sample=true` range 1、`eta=0`、final alpha 1。
- Timesteps：100 个 endpoint-rounded uniform 点，t=999 到0；完整列表与 scheduler 实际 `prev_timestep` 对照见 `evidence/smoke_result.json` 和正式结果 JSON。
- 初始噪声：每批使用 `torch.Generator(cuda:0).manual_seed(20261024 + batch_index)`。这与 VainF shell 默认 batch/seed 不同，是为公平比较而固定的配对 RNG；最终 50K noise bank 已逐 batch 证明匹配 P8。
- 图像：`(x/2+0.5).clamp(0,1)`，RGB 32×32 PNG；与 P8 保存格式相同。
- 公开 scheduler `step()` 使用固定 `prev_timestep=t−10`，而 timetable 在 9 个 transition 上要求下一个列表 timestep 是 `t−11`。P9 保留并报告这个公开实现行为，没有把它改成另一种更新规则。
- 公开 launcher 的 literal 默认单进程 batch128 会生成 `floor(50000/128)×128=49,920` 张；P9 显式生成 50,000 张以满足 FID-50K，并保留了可配对的 batch16 noise bank。

## 资源与原始文件

- 授权设备：Tesla V100-SXM2-32GB，UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。
- 生成耗时：6,408.93 秒（1.7803 小时）；FID 特征与距离计算：73.81 秒；实验代码记录的峰值显存 allocated/reserved 为 834.7/1,426.0 MiB。
- 生成前 GPU0 空闲 4,955 MiB；FID 前空闲 4,165 MiB；结束时空闲 4,403 MiB。共享服务进程未被终止或修改。
- 精确命令：`commands/formal.txt`。执行 wrapper SHA256：`65dd25b865a0ae339d900e353903afa0c4447eaf8981a04d910136068b2aacc9`。
- 原始 JSON：`../runs/public_ema_ddim100_paired_50k/result.json`；日志：`../runs/public_ema_ddim100_paired_50k/run.log`；逐批进度：`../runs/public_ema_ddim100_paired_50k/progress.json`。PNG 与 EMA checkpoint 不复制进验收目录。

## 实验能支持什么

本次结果强力支持：在 P8 已保存的这份公开 EMA 权重上，VainF 所链接的 Diffusers 100-step endpoint-uniform 代码路径可以在本地固定 CIFAR train FID 协议下得到约 4.39，与公开约 4.5 说法相近；相同 EMA 的 100-step endpoint schedule 比 P8 的 leading 50-step schedule 在本组固定噪声上取得低 2.6991 的 FID。

它不证明 P9 的完整 RNG、reference stats、进程数和生成命令与评论者当年完全一致；也不证明 DeMe 作者的 CIFAR baseline 或四个分支使用了这份 EMA checkpoint。它是公开协议的高可信数值复核，不是 DeMe 3.51 的复现。
