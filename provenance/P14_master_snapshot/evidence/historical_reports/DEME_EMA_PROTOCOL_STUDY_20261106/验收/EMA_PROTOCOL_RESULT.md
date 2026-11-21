# DeMe-P8：EMA 权重与 DDIM 协议对照结果

日期：2026-11-06 至 2026-11-08（EMA 50K 于 2026-11-06 完成；timestep 对照于 2026-11-08 完成）
工作区：`/raid/huanghonglin/workspace/Generative`
获准设备：Tesla V100-SXM2-32GB，UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`

## 结论摘要

- 公开 EMA 权重已从 VainF/Diff-Pruning release `v0.0.1` 获取。下载包大小 132,763,562 bytes；release 提供的 MD5 与本地值匹配，压缩包 SHA256、解压模型 SHA256 见 `assets/source/ema_download_manifest.json` 和 `assets/source/ema_extracted_manifest.json`。
- 该 EMA 导出与本地 Google Hub U-Net 参数结构兼容：state dict 均为 328 个键；有 48 个 attention key 需要按 `to_q/to_k/to_v/to_out.0` ↔ `query/key/value/proj_attn` 做名称映射；映射后全键、全 shape 严格加载成功，没有改写旧模型或 DeMe 权重。详见 `evidence/ema_weight_compatibility.json`。
- 固定噪声、50-step 本地 DDIM 的方向性 FID-2048：non-EMA 25.737141，EMA 19.771990，EMA−non-EMA = **−5.965151**。前 16 个 batch 的噪声 SHA256 与 P7 的噪声 bank 一致。该小样本结果只用于决定继续做一次 50K 确认，不能当作最终 FID。
- EMA 50K 评估已完成：**FID 7.092783475**。与既有 non-EMA 13.363527670 相差 **−6.270744195**；两者使用同一 reference、FID 实现、seed/batch 规则和 50-step DDIM。EMA JSON 保存全部 batch 的初始噪声 hash；P7 结果保存相同 seed/batch 配置，P7/P8 方向性检查直接核对了前 16 个 batch 的噪声 hash。EMA 本次生成耗时 7,296.4 秒，FID 特征提取 84.3 秒；进程峰值 CUDA allocated/reserved 为 366/490 MiB。完整记录见 `sampling_probe/ema50k.json` 和 `.log`。
- 固定权重 timestep 对照已完成：non-EMA 50-step、N=1,024 时 endpoint FID 40.1235、默认 41.7544（Δ=−1.6310）；EMA 100-step、N=1,024 时 endpoint FID 33.1172、默认 34.4232（Δ=−1.3061）。两项均配对相同初始噪声，只替换 timestep 列表；属于有限样本方向性结果，不足以宣称 50K 质量改善。精确序列和前一时刻错位见 `evidence/timestep_schedule_audit.json` 与 `sampling_probe/issue2585_*.json`。

## 1. P7 原始证据补齐

P7 验收目录中已有的 `evidence/` JSON/TXT、sampling probe 结果 JSON、协议摘要、命令、关键日志和执行脚本已复制到 `evidence/P7/`。未复制 PNG、50K 样本或模型 Checkpoint，也未重新计算 P7 已有 hash。

P7 真实基线为 Google Hub pinned snapshot `267b167dc01f0e4e61923ea244e8b988f84deb80` 的 non-EMA 权重，DDIM50、FID-50K = **13.3635276696**；模型文件和 FID reference SHA、精确 scheduler 配置与原始命令见复制的 P7 JSON/TXT。原始结果仍在 `deliverables/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluation/raw_ddpm_control_50k/`。

## 2. EMA 权重来源、转换和兼容性

### 来源

选用 [VainF/Diff-Pruning release `v0.0.1`](https://github.com/VainF/Diff-Pruning/tree/7fd58fb7f52b93e050a106b69be29f4811b9ea72) 的预转换包 `ddpm_ema_cifar10.zip`。其固定 tag 源码 `tools/convert_cifar10_ddpm_ema.sh` 指向 Heidelberg 托管的 `cifar10-ema-model-790000.ckpt`，再调用 `tools/convert_ddpm_original_checkpoint_to_diffusers_cifar10.py` 和 `tools/ddpm_cifar10_config.json` 转为 Diffusers U-Net。仓库 README 明确称此文件是 `google/ddpm-cifar10-32` 的 EMA 版本。对应脚本、配置、scheduler、原始 DDIM/CIFAR 采样代码已保存于 `assets/source/vainf_tag_sources/`，源文件 hash 与固定 commit `7fd58fb7f52b93e050a106b69be29f4811b9ea72` 记在 `source_manifest.json`。

压缩包 SHA256：`f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3`。压缩包内 Diffusers U-Net 权重 SHA256：`6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3`。这证明此次评估使用的是可追溯到公开转换链的文件；公开资料没有发布原始 TensorFlow EMA 文件的可核对 SHA256，因此不能声称完成了与 Google 原始文件的逐字节校验。

[pesser/pytorch_diffusion README](https://github.com/pesser/pytorch_diffusion/blob/304bdff2196db604fb66108b0bb2d4a19058b20f/README.md) 的 pinned README 说明 `ema_cifar10` 前缀加载平均权重，报告 CIFAR train FID non-EMA 12.13775、EMA 3.21213；代码的 `ckpt_util.py` 将两份原始权重都指向 `model-790000.ckpt`，并列出原始 CIFAR/EMA checkpoint MD5 `82ed3067fd1002f5cf4c339fb80c4669` / `1fa350b952534ae442b1d5235cce5cd3`。VainF 转换脚本使用与 pesser `ema_cifar10` 相同的 Heidelberg URL。pesser `Diffusion.denoise()` 默认遍历完整 1000 个时刻并在每步采样噪声，所以其表格不是本地 50-step DDIM 协议。README 另报告 CIFAR validation FID non-EMA 14.30163、EMA 5.274105。源代码见 `assets/source/pesser_pytorch_diffusion__diffusion.py` 和 `pesser_pytorch_diffusion__ckpt_util.py`；这里引用 pesser 源文件公布的 MD5，没有下载原始 TensorFlow checkpoint 重算它们。这是独立的 EMA 效果证据，不等同于本地 Diffusers 控制实验。

与 Hub non-EMA 的关系：VainF 转换脚本把 EMA 文件命名为 `cifar10-ema-model-790000.ckpt`，与原始训练 checkpoint 体系和 CIFAR 配置相符；Hugging Face 讨论称 Google Hub 文件为 non-EMA。两个 U-Net 的 state-dict 结构及形状兼容，且参数值确实不同。但 Hub snapshot 没有公开把其文件 SHA 与该 790,000-step TensorFlow checkpoint 精确绑定的元数据。因此本实验严谨地比较的是“公开 VainF EMA 导出”与“pinned Google Hub non-EMA 导出”，不能把差值当成同一步训练状态上只改变 EMA averaging 的完全单变量消融。

[Hugging Face Discussion #10](https://huggingface.co/google/ddpm-cifar10-32/discussions/10#646a1aec96cfe72aef787baf) 中，Diffusers 维护者称 Hub checkpoint 为 non-EMA；账号 `Vinnnf` 的评论称转换的 EMA 权重在 100-step DDIM、50K 下达到 FID 4.5，并链接 VainF 转换脚本。这里记录为公开账号评论，不据此认证发言人的现实身份。

### 结构映射

本地 pinned Hub 模型和 EMA export 均有 328 个 state-dict 张量。EMA export 使用新 attention 命名，本地版本使用旧命名。仅对名称做一对一映射：

| EMA 导出键 | 本地固定 Diffusers 键 | 数量 |
|---|---|---:|
| `to_q` | `query` | 12 |
| `to_k` | `key` | 12 |
| `to_v` | `value` | 12 |
| `to_out.0` | `proj_attn` | 12 |

映射后无缺失键、无额外键、无 shape mismatch，`strict=True` 加载通过；U-Net 为 35,746,307 参数。配置结构除 Diffusers 版本标记和默认值显式写法外一致。相对 non-EMA Hub 权重，EMA 与其权重差异的相对 Frobenius norm 为 0.05962。该映射只发生在 P8 新建的采样模型对象中，没有保存或覆盖既有 Full DeMe Checkpoint。

## 3. 固定协议 EMA / non-EMA 结果

| 检查 | non-EMA | EMA | EMA−non-EMA | 说明 |
|---|---:|---:|---:|---|
| 方向性 FID-2048，50-step 本地 DDIM | 25.737141 | 19.771990 | **−5.965151** | 同噪声 bank、同 reference、同实现；小样本方向性结果 |
| 正式 FID-50K，50-step 本地 DDIM | 13.363528 | **7.092783** | **−6.270744** | 同 reference/采样器/seed 规则；前 16 batch 噪声 hash 已直接核对 |

FID reference 是 CIFAR-10 train 50K `pytorch-fid==0.3.0` statistics，SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。EMA 使用同一 Hub `DDIMScheduler` 配置：1000 train steps、linear beta 0.0001→0.02、epsilon prediction、`clip_sample=true`、`eta=0`、50 inference steps。初始噪声 seed 规则为每 batch `torch.Generator(cuda:0).manual_seed(20261024 + batch_index)`，batch=16。directional probe 的逐 batch 噪声 hash 和实际 timestep、显存、耗时在 `sampling_probe/ema50_probe.json`。

FID-2048 的 Inception 特征维数也是 2048，存在有限样本偏差；不能用其绝对值比较论文 4.42，也不把它解释为跨训练随机种子不确定性。EMA 与 non-EMA 的差异目前只代表这两个固定 checkpoint、这套配对噪声和本地协议的差异。

### 50K 结果及解释边界

EMA FID-50K 为 **7.092783475037436**；non-EMA 历史 FID 为 **13.363527669648647**，差值 `EMA−nonEMA = −6.270744194611211`。二者都是在同一 reference（SHA256 `c19ce14b…fe6043`）、`pytorch-fid==0.3.0` pool3、50-step 本地 leading DDIM、seed 20261024、batch 16 规则下的结果。EMA 的每 batch 初始噪声 hash 保存于 `ema50k.json`；P7 raw 50K JSON 记录了相同 seed/batch 配置，且 P7/P8 的固定噪声 probe 核对了前 16 个 batch 的初始噪声 hash。历史 raw JSON 未保存完整的 3,125 项噪声 hash 清单，因此完整 50K 的对应性依据是相同生成器协议，直接 hash 核对范围为前 16 个 batch。

相对论文 4.42，本地 EMA 仍高 **2.672783**。本地 raw→论文的数值间距是 `13.363528−4.42=8.943528`；观察到的 EMA/non-EMA checkpoint 间距占其约 **70.1%**。这只是“两个具体导出权重在固定本地协议下的实测差距比例”，不是 EMA averaging 单独解释了 70.1% 的因果结论：Google Hub non-EMA 快照没有可核对的原始 TensorFlow checkpoint hash，无法证明它与 VainF 790K EMA 导出的训练步、原始模型和 EMA 维护状态完全一致。

EMA 50K 任务总时长 7,384.4 秒（约 2.05 小时），其中生成 7,296.4 秒、FID 特征提取 84.3 秒。该进程峰值 allocated 383,953,920 bytes（约 366 MiB），reserved 513,802,240 bytes（约 490 MiB）。GPU 报告显示测试期间仍有其他进程占用显存；这里只记录本进程峰值和脚本观测值，没有影响其他进程。结果与完整 seed/timestep/显存信息见 `sampling_probe/ema50k.json`，关键日志见 `sampling_probe/ema50k.log`。

## 4. DDIM timestep 实现差异

P7 本地 Diffusers 0.15.0.dev0 的 DDIM50 实际 timestep 为 `[980, 960, 940, …, 20, 0]`。这是 1000 个训练点、50 个推理点时 `step_ratio=1000//50=20` 的 leading 序列。

[Diffusers Issue #2585](https://github.com/huggingface/diffusers/issues/2585) 提议把 timestep 选取改为覆盖 0 到 999 的端点 linspace；Issue 中给出的 50-step 期望序列是 `[999,979,958,938,…,20,0]`。讨论对“是否算 bug”有不同意见，维护者指出原 DDIM 代码本身有相同的 schedule 取法；后来评论还指出，改 timestep 后 `step()` 的 `prev_timestep` 也需要同步处理。

固定 VainF `v0.0.1` scheduler 源码实际采用 `round(linspace(steps_offset, num_train_timesteps-1, num_inference_steps))`，但其 `step()` 仍用固定 `num_train_timesteps//num_inference_steps` 回推前一个 timestep。于是 endpoint 50-step 有 30 个间隔 20 和 19 个间隔 21，其中 19 次 `prev_timestep` 不等于列表中的下一个 timestep；100-step endpoint 有 9 个间隔 11。P8 会按此真实 VainF 实现做固定权重对照，不把它包装成更改后完全自洽的理论修复。

此外，VainF 固定 tag 的 `exp_code/scripts/sample_cifar_pretrained.sh` 是另一条协议：100 steps、eta=0、EMA、原始 DDIM 的 `skip_type=quad`。其 `seq = int(linspace(0,sqrt(1000*0.8),N)^2)`，100 点最高约为 t=800；这是 quadratic schedule，和本地 `[990,…,0]` 均匀序列、Issue #2585 的端点 linspace、论文中的 Adaptive cosine schedule 都不是同一时间表。由于原始 `generalized_steps` 还使用相邻子序列 timestep 计算 `prev_timestep`，不能只换 Diffusers 的 timestep 数组就声称完全复现 quad 原方法。

### timestep 对照结果

| 固定权重与样本数 | 本地默认 schedule FID | VainF endpoint FID | 差值 | 初始噪声 |
|---|---:|---:|---:|---|
| non-EMA，50 steps，N=1,024 | 41.754438 | 40.123458 | **−1.630979** | 已有 P7 前 1,024 张与同 seed bank endpoint 配对 |
| EMA，100 steps，N=1,024 | 34.423228 | 33.117161 | **−1.306066** | 两组按同一 seed+batch 规则重新生成 |

两项都是小样本 FID 点估计，只能说在本次噪声 bank 上 endpoint 方向较好；FID 的有限样本波动未通过 bootstrap 或多 noise bank 量化，不能据此宣称显著改善或与任何 50K FID 直接比较。endpoint 规则匹配 VainF vendored `set_timesteps`（端点 round-linspace），但其 scheduler `step()` 沿用固定 stride 推算前一 timestep；50-step 有 19 次、100-step 有 9 次 `prev_timestep` 与列表下一个值不一致。因此这验证的是社区实际补丁行为，不是对一个 fully consistent 的非均匀 DDIM 积分器的比较。

## 5. 对六个问题的回答

1. **EMA 与 non-EMA 的 FID-50K 差异是否真实存在？** 是。在这两份公开导出权重、固定本地协议下，50K FID 从 13.363528 降至 7.092783，差值 −6.270744。差值是实际评估结果；但由于两个导出文件未通过原始 checkpoint hash 证明属于完全相同训练状态，不能称作严格的同一步 EMA-only 因果消融。
2. **EMA 能解释本地 13.36 与论文 4.42 差距多少？** 对当前检查点对，数字上差距减少 6.270744，约占本地 raw 与论文 4.42 间距的 70.1%；EMA 本地 FID 距 4.42 仍差 2.672783。该比例不等于对论文差距的因果归因，也不证明论文采用此 VainF EMA 文件。
3. **固定权重时 timestep 调整有何影响？** 本次 endpoint 序列在两个 1,024 样本配对探测中分别低 1.6310（non-EMA 50-step）和 1.3061（EMA 100-step）。幅度只作为弱方向证据；endpoint 与 scheduler 固定 stride 的 `prev_timestep` 存在错位，且没有 50K timestep 对照，不能认定该改动可靠地解释大部分 FID 差距。
4. **社区 EMA FID 4.5 能否按本地协议复核？** 尚不能。社区评论报告的是 100-step DDIM、50K，并提及修改 scheduler；本地完成的是 50-step、50K EMA（FID 7.0928）和 100-step endpoint/default 的 1K 小样本比较。协议规模不同，1K 结果不能复核 4.5。原始 VainF CIFAR 脚本另使用 100-step、eta=0、quadratic skip（最高 t≈800），而不是这里的 leading/endpoint schedule。社区账号评论中的实际命令、checkpoint hash 和 reference 未公开齐全。
5. **接近 4.42 是否证明这是 DeMe 作者的模型？** 否。论文表格没有公开其 CIFAR base checkpoint 的精确文件 hash；VainF 的公开 EMA 转换文件可追溯，但没有证据把它与 DeMe 4.42 表格行的权重身份逐字节绑定。
6. **是否应从 EMA 基座重训 Full DeMe？** 目前不应自动启动。需要先确认作者 4.42 行与四分支初始化所用的 exact base/EMA checkpoint、EMA 步数/decay，以及公开 DeMe CIFAR merge/projection 配置。若作者无法确认，EMA 基座重训应作为一项新的公平对照，而不能替换现有 non-EMA Full DeMe Baseline。

## 6. 最终判断与下一步

- 社区所称的 FID 4.5 不是当前本地协议下已复核的结果；本地 EMA/50-step/50K 得到 7.0928，endpoint 小样本差异不足以推断 100-step/50K 会达到 4.5。原始 DDIM quadratic sampling 也与所测 endpoint 规则不同。
- EMA 与 non-EMA 固定协议有很大的实测 FID 差异，说明权重选择足以实质影响当前 raw DDPM FID；但尚未证明它解释了论文设置中同一模型的相同比例。
- **当前没有证据值得从 EMA 基座重训 Full DeMe。** 若要把该训练作为忠实复现，尚需作者确认论文 raw 4.42、四分支初始化所用的确切权重/hash、EMA 训练步与 decay、DeMe 表格采样 timetable，以及 CIFAR projection/merge 细节。若确认不了，EMA-base 4×20K 应作为独立的初始化对照实验，而不是覆盖现有 non-EMA baseline。
- 没有重新训练 DeMe、Adapter-only 或 MA-BA；没有覆盖历史 Checkpoint；未重新生成 non-EMA 50K 图像。P8 已完成要求的单次 EMA FID-50K 和两个小规模 timestep 对照。报告所引证据、JSON、配置、精确命令及日志保存在本目录。
