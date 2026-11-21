# P9：公开 EMA 100-step DDIM 协议重建

## 结论

社区报告的 FID≈4.5 最有来源依据的公开执行路径，是 Hugging Face Discussion #10 在 2023-09-07 给出的链接：VainF/Diff-Pruning 的 `scripts/sample_ddpm_cifar10_pretrained.sh` → `ddpm_sample.py` → vendored Diffusers `DDIMPipeline`。它使用转换后的 CIFAR EMA checkpoint，并设置 100-step DDIM。该路径默认 `skip_type=uniform`，即端点均匀 timestep 列表；它不是 VainF 仓库另一个 CIFAR `prune.py` 入口使用的原始 DDIM `skip_type=quad`。讨论由账号 `Vinnnf` 发布；这里只能确认账号在公开页面所作的声明，不据此认证现实身份。

Hugging Face 讨论先在 2023-05-21 报告 EMA 100-step DDIM FID=4.5；2023-09-07 又在回复中明确链接“50k samples, FID=4.5, 100-step DDIM”的脚本。源文件快照来自 VainF/Diff-Pruning commit `9f3a3abdd55969b3241f7d15a0c746ebe32dc1c0`（提交时间 2023-09-02 UTC）。P8 固定 tag `v0.0.1` 提供 EMA checkpoint；启动 shell SHA 相同。P8 tag 的 scheduler 固定使用 endpoint-uniform 序列，2023-09 快照把 `skip_type=uniform` 显式设为默认，并新增 `quad` 选项；默认 uniform 时间表的数学规则相同。Discussion 没有给出当年完整命令行、日志或 FID stats 文件 hash，因此本实验属于可追溯的公开协议复核，不是对作者当年运行状态逐字节重演。

## 来源链与参数

| 环节 | 公开实现 | P9 使用方式 |
|---|---|---|
| EMA 权重 | VainF/Diff-Pruning release `v0.0.1` 的 `ddpm_ema_cifar10.zip`；P8 已保存来源和 hash | 复用同一 EMA 导出，不重新下载、不写回文件 |
| 启动脚本 | `scripts/sample_ddpm_cifar10_pretrained.sh`，只显式传 `batch_size=128` 与 EMA model path | 固定 batch 16 以配对 P8 noise bank |
| Python 入口 | `ddpm_sample.py`，目录模型通过 `UNet2DModel.from_pretrained` 和 `DDIMScheduler.from_pretrained(..., subfolder="scheduler")` 装入 `DDIMPipeline` | 使用相同 checkpoint / scheduler config；在已验证的 P06 Diffusers 环境运行 |
| 默认采样参数 | `total_samples=50000`、`ddim_steps=100`、`seed=0`、`skip_type=uniform` | 恰好生成 50,000 张；同 P8 使用 batch-wise seed `20261024+i` |
| 真实图片 reference | VainF README 要求由 CIFAR-10 train PNG 目录生成 stats；公开仓库没有找到该次报告的 `.npz` | 使用 P8/P7 固定 CIFAR-10 train 50K `pytorch-fid==0.3.0` reference |

链接脚本实际计算 `floor(total_samples / (batch_size * num_processes))` 个 batch。单进程、默认 50,000/128 实际落盘 49,920 张；作者可能使用了不同 batch、进程数或命令参数，但历史日志未公开。P9 明确用 batch 16 将 50,000 整除，且把同一噪声 bank 配给 P8 的 EMA 50-step 结果。P8 记录的 seed 是每批独立 `torch.Generator(cuda:0).manual_seed(20261024 + batch_index)`；P9 已通过 smoke 核实首批 noise SHA 与 P8 完全一致。该 RNG/batch 调整只用于严格配对评估；它与公开 launcher 默认 seed/batch 不同，必须将 P9 结果称为“source-audited protocol replication”，不能声称原始命令逐参数复现。

EMA 权重 SHA256 `6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3`、release archive SHA256 `f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3` 沿用 P8 manifest，本轮没有重算。P9 对 EMA state dict 仅将 attention key 名 `to_q/to_k/to_v/to_out.0` 映射为本地固定模型的 `query/key/value/proj_attn`；严格加载 328 个参数张量成功。权重没有被修改或重新保存。

## 100-step timetable 与 scheduler 更新

官方 vendored `scheduling_ddim.py` 的 `uniform` 规则：

```text
ratio = (num_train_timesteps - 1) / (num_inference_steps - 1)
t = round(arange(0, num_inference_steps) * ratio)[::-1]
```

对 1,000 个训练 timestep 和 100 个推理 step，smoke 实测的完整列表为：

```text
[999,989,979,969,959,949,938,928,918,908,898,888,878,868,858,848,838,827,817,807,
 797,787,777,767,757,747,737,727,716,706,696,686,676,666,656,646,636,626,616,605,
 595,585,575,565,555,545,535,525,515,505,494,484,474,464,454,444,434,424,414,404,
 394,383,373,363,353,343,333,323,313,303,293,283,272,262,252,242,232,222,212,202,
 192,182,172,161,151,141,131,121,111,101,91,81,71,61,50,40,30,20,10,0]
```

另一个 CIFAR 采样入口 `exp_code/scripts/sample_cifar_pretrained.sh` 使用 `prune.py --timesteps 100 --eta 0 --skip_type quad --use_ema`。它属于仓库中的原始 DDIM 采样路径，并非 Discussion #10 在 9 月回复链接的 Diffusers 脚本；不能将二者当作同一 FID=4.5 协议。

源码中的 quad 列表是 `int(linspace(0, sqrt(1000×0.8), 100)^2)`，升序单调、100 个位置但只有 96 个唯一 timestep；重复位置是 `0` 出现四次、`2` 出现两次（共 4 个额外重复）。`generalized_steps()` 逐项保留这些值，不去重；令 `seq_next=[-1]+seq[:-1]`，反向遍历每对当前/前一列表时刻。eta=0 时重复 timestep 的状态更新代数上为恒等映射，但每个重复位置仍多做一次 U-Net 前向。P9 不运行这条独立采样协议。

VainF 的 timestep 列表与其 scheduler `step()` 不是完全一致的非均匀积分步进：`step()` 仍固定计算 `prev_timestep = timestep - 1000 // 100 = timestep - 10`。本次真实 schedule 有 9 个列表相邻 timestep 与这个 `prev_timestep` 不同：`949→939` 而下一次 U-Net 使用 `938`；其余 8 处也在附带的 `evidence/smoke_result.json` 中逐项列出。终点 `t=0` 的代码以 `prev=-10` 进入 `final_alpha_cumprod=1` 分支。P9 保留这项公开代码行为，不自行修复；否则就不是对该脚本的复核。

DDIM 每步使用 EMA U-Net 的 epsilon 预测，scheduler 为线性 beta `0.0001→0.02`、1,000 train steps、`clip_sample=true`/range 1、`prediction_type=epsilon`、`eta=0`。终端图像按 `(x/2+0.5).clamp(0,1)` 转为 RGB 32×32 PNG。初始噪声 shape 为 `[16,3,32,32]`。

## 数值 smoke

P9 wrapper 复用本地 scheduler 的同一 `step()` 数学实现，并逐步运行来源脚本的单 U-Net-forward DDIM 循环。P06 本地 DeMe pipeline 会为可视化特征额外前向一次；该特征没有进入 scheduler 更新。P9 wrapper 仅省略该未使用前向，避免把公共评估算量翻倍。两条 pipeline 在相同 EMA、100-step schedule 与固定初始噪声下对 16 张结果逐像素一致，uint8 最大差为 0；首批初始噪声 SHA 与 P8 记录相同。结果位于 `evidence/smoke_result.json`。

## 评价协议差异

P9 和 P8 共用真实 CIFAR-10 train 50K reference（SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`）、pytorch-fid 0.3.0、InceptionV3 pool3 2048D 和 PNG 预处理，因此两次本地模型评估可做固定 checkpoint / 噪声 bank 下的 timestep 比较。VainF 当年 `fid_score.py` 与 pytorch-fid 0.3.0 的 Inception 实现相同；其仓库没有公开 4.5 评估实际使用的 stats `.npz` 或逐次命令日志，故 reference 文件是否相同仍为 UNKNOWN。

DeMe 论文补充实验细节写明：DDPM 用 50-step DDIM；无条件数据集生成 50K 图像作 FID；合并系数搜索每个候选用 5K 样本、最终表格报告 FID-50K。CIFAR 技巧消融段则明确写了 100-step DDIM。论文没有在这些段落公开精确 timestep 表、`prev_timestep` 实现细节或 reference stats 文件 hash。故本 P9 的 VainF 100-step protocol 是复核社区约 4.5 的实验；它不能直接替代论文主要 DeMe 表格所述的 50-step 评估协议。

## 可追溯来源

- [HF Discussion #10：4.5 声明及 2023-09-07 的 50K 复核脚本链接](https://huggingface.co/google/ddpm-cifar10-32/discussions/10)
- [VainF 2023-09-02 快照：启动 shell](https://github.com/VainF/Diff-Pruning/blob/9f3a3abdd55969b3241f7d15a0c746ebe32dc1c0/scripts/sample_ddpm_cifar10_pretrained.sh)
- [VainF 2023-09-02 快照：Python 采样入口](https://github.com/VainF/Diff-Pruning/blob/9f3a3abdd55969b3241f7d15a0c746ebe32dc1c0/ddpm_sample.py)
- [VainF 2023-09-02 快照：vendored DDIM scheduler](https://github.com/VainF/Diff-Pruning/blob/9f3a3abdd55969b3241f7d15a0c746ebe32dc1c0/diffusers/schedulers/scheduling_ddim.py)
- [Diffusers issue #2585：端点 timestep 例子和原始实现讨论](https://github.com/huggingface/diffusers/issues/2585)
- [VainF `v0.0.1` 的另一条原始 CIFAR `quad` 采样入口](https://github.com/VainF/Diff-Pruning/blob/7fd58fb7f52b93e050a106b69be29f4811b9ea72/exp_code/scripts/sample_cifar_pretrained.sh)
- [DeMe 论文 v2：Table 1 的 CIFAR FID 3.51](https://arxiv.org/html/2410.06664v2)

源文件、hash 和快照 commit 信息见 `source_snapshots/main_at_2023-09-07/manifest.json` 与 `source_snapshots/current_main/manifest.json`。正式 50K 运行细节见 `02_EMA_100STEP_50K_RESULT.md` 和 Linux 原始日志。
