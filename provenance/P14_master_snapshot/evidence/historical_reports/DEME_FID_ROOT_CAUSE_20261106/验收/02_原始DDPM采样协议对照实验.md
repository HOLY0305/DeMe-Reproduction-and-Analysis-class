# 原始 Google DDPM 采样协议对照实验

## 问题与设计

固定未经 DeMe 微调的 `google/ddpm-cifar10-32` 快照，在相同图像保存、reference、FID 特征提取条件下比较：50-step DDIM、100-step DDIM、1000-step ancestral DDPM。没有重新训练，也没有重跑历史 50K 采样：50-step FID-50K 和其前 256 张旧样本直接复用。新生成协议只跑各 256 张作方向性探针。

- 模型 snapshot：revision `267b167dc01f0e4e61923ea244e8b988f84deb80`；本地 safetensors SHA256 `1558dbe3…cd49f0f`。固定模型目录和 `.bin`/safetensors 哈希见原始结果 JSON。
- 计算：V100 UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`；FP32；PyTorch `2.0.0+cu118`、Diffusers `0.15.0.dev0`、pytorch-fid `0.3.0`。
- 随机噪声：seed 20261024，每批 16 张，batch generator seed=`20261024+batch_index`。100-step DDIM 与 1000-step DDPM 16/16 个 batch 的初始噪声 SHA256 一致。历史 50-step 头 16 张重新生成后与历史 PNG 逐像素相同，故复用其前 256 张作为锚点。
- 所有 FID 走同一个 `pytorch-fid==0.3.0` InceptionV3 pool3 (2048D)，使用同一 CIFAR-10 train 50K reference stats，SHA256 `c19ce14b…fe6043`。全部输出为 256 张 RGB 32×32 PNG。

## 真实采样与 FID 结果

| 协议 | 实际 inference timesteps | FID-256 | 新生成时间 | 峰值 CUDA allocated |
|---|---|---:|---:|---:|
| DDIM 50 | `[980, 960, …, 20, 0]`，共 50 步 | 95.423774 | 复用旧样本；仅 16 张锚点检查用 2.98 秒 | 未记录（未完整重跑此协议） |
| DDIM 100 | `[990, 980, …, 10, 0]`，共 100 步 | 92.112149 | 70.688 秒 / 256 张 | 383,963,648 B |
| ancestral DDPM 1000 | `[999, 998, …, 1, 0]`，共 1000 步 | 96.632381 | 352.751 秒 / 256 张 | 348,353,024 B |

三组 FID 特征提取耗时分别为 126.910、118.802、112.738 秒。1000-step DDPM 的采样时间约为 DDIM100 的 4.99 倍。

三组共同的 scheduler 参数：1000 training timesteps、linear beta 从 0.0001 到 0.02、epsilon prediction、`clip_sample=true`、`clip_sample_range=1`、`set_alpha_to_one=true`、`steps_offset=0`；DDPM variance type 为 `fixed_large`。DDIM pipeline 的 `eta` 默认 0.0。全部参数与完整 1000 个 timestep 值保存在 `sampling_probe/protocol_comparison_summary.json`。

历史 50-step DDIM 50K：FID **13.363527669648647**，seed 20261024，reference 同上，生成耗时约 7,219 秒。完整历史记录：`deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/raw_ddpm_control_50k/result.json`。

## 如何解释

该探针在固定 checkpoint 下看到 100-step DDIM 的 FID 点估计比 50-step 低 3.3116，1000-step ancestral DDPM 则比 50-step 高 1.2086；100-step DDIM 比 1000-step 低 4.5202。它说明 sampler 和步数可能改变生成质量，但**不能把 256 样本差值换算成 50K FID 差值**。

原因是生成样本仅 256 张，而特征维数为 2048；FID 协方差估计在此规模下有限样本偏差和波动都很大。本次没有做有效的 50K 推断区间，也没有把 FID-256 与论文 4.42/3.51 比较。噪声配对降低了随机起点差异，但没有消除有限样本统计误差；我们也没有进行成对 bootstrap。因此当前证据只支持“在这个小探针中 DDIM100 点估计较低”，不支持“多 50 个步数改善了 3.31 FID”或“祖先 DDPM 一定变差”。

## 文献协议核对

- DeMe 论文的 Table 1 写 CIFAR-10 `Before-finetuning [15] = 4.42`、`After Merge = 3.51`；参考文献 [15] 是 Ho、Jain、Abbeel 的 DDPM。Ho 原论文报告 CIFAR-10 FID 3.17，并说明以训练集计算 FID。DeMe 的实现细节写明 DDPM 采用 50-step DDIM、非合并系数搜索用 5K、报告结果用 50K。**但是 Table 1 没有单独列出 4.42 行所用权重文件、精确 timestep 序列和 FID 实现；不能只凭其引用 Ho 就断言 4.42 是 Ho 的 3.17，也不能只凭全局“50-step DDIM”就断言该表行完全遵循相同权重和协议。**
- Hugging Face `google/ddpm-cifar10-32` Discussion #10 中，一条名为 `Mqleet` 的账号在 2024-06-19 报告：50K、100-step DDIM 得到 FID 11.214451。该帖子支持“相同 Hub 模型系列在另一 100-step 实验仍可能显著高于 3.17”的观察；账号名称不能认证现实身份，评论没有附足以复算的完整权重和 FID 配置，故它是社区证据，不是受控论文结果。
- 同一讨论中 Diffusers 维护者称 Hub 上的 checkpoint 是 non-EMA；另一用户报告将官方 EMA checkpoint 转为 Diffusers 后，100-step DDIM、50K 得到 FID 4.5。它是一个很具体的**模型权重/EMA 差异候选**，但并非本地同条件对照。
- Adaptive Time-Stepping Schedules 报告 50 个离散点下 `DDIMs (Cosine schedule)` 的 FID 11.91。表中明确写的是 Cosine schedule，不能视作本地由 Diffusers 生成的均匀 timestep `[980,960,…,0]`；文章表格没有提供足以证明二者 timestep 序列相同的信息。

参考： [DeMe 论文](https://arxiv.org/html/2410.06664v2)、[Ho et al. DDPM](https://arxiv.org/abs/2006.11239)、[Google DDPM model card](https://huggingface.co/google/ddpm-cifar10-32)、[Hugging Face FID 讨论 #10](https://huggingface.co/google/ddpm-cifar10-32/discussions/10)、[Adaptive Time-Stepping Schedules](https://proceedings.mlr.press/v244/chen24c.html)。

## 原始产物

- 完整 JSON：`sampling_probe/result.json`；补充摘要与文件哈希：`sampling_probe/protocol_comparison_summary.json`。
- 日志：`sampling_probe/run.log`；运行命令：`sampling_probe/command.txt`；运行代码：`run_sampling_protocol_probe.py`。
- 新样本目录：`sampling_probe/samples_ddim100_256/`、`samples_ddpm1000_256/`；50-step anchor 由历史样本软链接复用：`samples_50_ddim_reused_256/`。
