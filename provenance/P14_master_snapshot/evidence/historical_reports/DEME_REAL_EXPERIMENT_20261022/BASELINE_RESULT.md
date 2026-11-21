# DeMe CIFAR-10 Baseline 结果

更新时间：2026-10-23。四个分支各完成 20K 有效更新；合并、50K 生成及本地 FID 已完成。当前等权合并 FID-50K 为 **10.48794**。同一采样和评估条件下，原始 DDPM FID-50K 为 **13.36353**，DeMe 低 **2.87559**。这是本地协议下的真实改进；尚无独立 seed 重复，不能据此声称统计显著。

| 分支 | timestep 区间 | 有效更新 | 成功训练耗时 | train ε-loss 均值 | CUDA 峰值 allocated / reserved |
|---|---:|---:|---:|---:|---:|
| 0 | [0,250) | 20,000 | 1:37:48 | 0.0651503 | 4.287 / 4.752 GB |
| 1 | [250,500) | 20,000 | 1:35:10 | 0.0206384 | 4.287 / 4.752 GB |
| 2 | [500,750) | 20,000 | 1:34:04 active time across two attempts | 0.0129807 | 4.287 / 4.752 GB |
| 3 | [750,1000) | 20,000 | 1:34:51 | 0.0112205 | 4.287 / 4.750 GB |

成功训练段合计约 **6:21:53**。Branch 2 首次恢复因 EMA shadow 留在 CPU、学生参数在 CUDA 而失败；最小修复是在 `accelerator.load_state` 后将 EMA 移至 accelerator，随后从 checkpoint-10,000 续训，没有重做已完成更新。错误和修复的详细日志在 `runs/formal_baseline_20261022/branch_02/`。

## FID 结果及条件

| 模型 | FID-50K | 与论文报告值之差 |
|---|---:|---:|
| 原始 `google/ddpm-cifar10-32` | 13.36353 | 比论文 DDPM 4.42 高 8.94353 |
| DeMe 四支合并 | 10.48794 | 比论文 DeMe 3.51 高 6.97794 |

raw control 与 DeMe 使用相同的固定 Hub 快照、50-step DDIM、50,000 张生成图、每批 16 张、相同 batch seed 序列、同一 CIFAR-10 train reference、`pytorch-fid==0.3.0` InceptionV3 pool3/2048D。reference stats SHA256 为 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。raw control 采样用时 7,219 秒，FID 特征计算约 75.5 秒；峰值显存 0.719 GB allocated / 1.252 GB reserved。样本、结果和日志位于 `runs/formal_baseline_20261022/evaluation/raw_ddpm_control_50k/`。

采样源码固定哈希：`pipeline_ddim.py` `6297a9a4c2ae258514f057bee68dfc8dd26473eb26bf01ffccfe97aa44f03f4d`，`scheduling_ddim.py` `f206220669b31ccec63676a4d62483fd250d6b196e494a5c7f18afba7e913cee`。预训练 safetensors SHA256 `1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f`；模型配置 SHA256 `49579448cd5728fb83f14186de12464eee143d2f5dccb11b8e13744d712eae9d`，scheduler 配置 SHA256 `da5d9d26605d2aab854e8f2f2b26d3a407618de17b948bdb7d3846fb0561c7d3`。这些本地资产为后续复核提供了固定对象，但不能与论文未公布的文件哈希逐项比较。

训练配置为固定 `google/ddpm-cifar10-32` 本地快照、四个 250-timestep 区间、每支 20K updates、batch 64、learning rate 2e-4、`kd_global_ratio=0.4`、EMA 与 adapter。CIFAR-10 train split 为固定 revision `0b2714987fa478483af9968de7c934580d0bb9a2` 的 UofT Hub 数据，50,000 张 32×32 RGB 图。分支 checkpoint SHA256、训练源码 SHA256 和合并评估配置保存在 `runs/formal_baseline_20261022/evaluation/evaluation_plan.json`。

合并规则是 DeMe 原方法 `theta_0 + sum_i w_i * (theta_i - theta_0)`；当前权重 `(0.25,0.25,0.25,0.25)`。公式核查最大绝对误差 `2.384185791015625e-07`。合并权重 SHA256：`b2a061c3e07cc58c1d8d222c1a1d56ba4ad71490dfd1fa6366f058f50eac4f61`。DeMe 50K 样本保存在 `runs/formal_baseline_20261022/evaluation/final_samples_50k/`，FID 记录在 `evaluation/final_fid.json`。

系数粗搜索测了 17 个 5K 候选，等权点最好，FID-5K `14.99459`。补齐的 12 个等权邻域单向 0.25 系数转移 FID-5K 为 `15.00356` 至 `15.23567`，全部比等权点高；最好的 B0→B1 转移也高 `0.00897`。因此未触发 50K 确认，最终仍保留等权 merge。完整逐候选结果和日志在 `evaluation/merge_refinement_20261023.json` 与 `merge_refinement_20261023.log`。这个结果只说明本次 0.25 单向邻域未找到更好的 5K 候选，不代表全系数空间最优。

## 与论文的协议核对及差距来源

论文报告 CIFAR-10 使用 N=4、每支 20K、batch 64、learning rate 2e-4、p=0.4、50-step DDIM 和 50K FID 样本；这些主要数字与本次一致。[DeMe 论文实验细节](https://arxiv.org/html/2410.06664v2) 官方仓库的环境文件也固定 `pytorch-fid==0.3.0`，与本地版本一致；README 链接的评估压缩包包含 `cifar10_fid.npz`，并非只有 Church reference。[官方环境文件](https://github.com/MqLeet/DeMe/blob/main/environment.yml)、[官方 README](https://github.com/MqLeet/DeMe#dataset-preparation-an-example-on-lsun-church)

本地 FID reference 是 UofT Hub 固定 CIFAR-10 train split 的 50K PNG，reference stats SHA256 为 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。从官方仓库链接的压缩包提取的 CIFAR stats 已保存在 `runs/formal_baseline_20261022/evaluation/reference/deme_repo_cifar10_fid.npz`，SHA256 `7b1934ae2ecf2457cbd81c7c6fc2bd2660508ccd817a69031f22396db0e61020`。与本地 stats 相比，均值最大绝对差 `0.0015224`、协方差最大绝对差 `0.0003359`，相对 L2 差均小于 `8e-4`。官方 NPZ 没有注明参考 split、特征提取器或预处理，所以 exact provenance 仍为 **UNKNOWN**。对 horizon Equal/Skew 同一批 50K 图像改用官方 stats 计分，FID 分别为 `10.524300` 与 `10.473187`，差 `−0.051113`；与本地 reference 的差 `−0.051099` 一致。point 结果和特征 hash 在 `runs/formal_baseline_20261022/evaluation/paired_fid_sampling_uncertainty.json`。此外，复用 raw DDPM 已有的 50K PNG，以相同 `pytorch-fid==0.3.0` CLI 对官方 CIFAR stats 重新计分为 `13.366581`；本地 reference 已保存分数为 `13.363528`，仅高 `0.003054`。reference stats 的选择不能解释 raw DDPM 相对论文高出的 `8.94` FID。raw 输出原记录在 `evaluation/raw_ddpm_control_50k/result.json`，reference 比较记录在 `evaluation/fid_reference_sensitivity_raw_ddpm.json`；本次只重算 reference，不重生成样本。

本地评估使用 50-step DDIM，载入的 scheduler 为 1,000-step linear-beta、epsilon prediction；实际步点是 `[980, 960, …, 20, 0]`，`eta=0`。论文公开了 50-step 数字，但没有给出可以独立核对 timestep rounding/offset 的完整采样配置，故逐点完全一致为 **UNKNOWN**。生成结果经 `(x*255).round().astype(uint8)` 转为 RGB 32×32 PNG；官方 DeMe DDIM pipeline也做相同转换。FID 输入统一经 PIL RGB、`ToTensor`、Inception pool3 2048D 和 299×299 bilinear resize。PyTorch-FID 文档提醒其与 TensorFlow backend 的插值差异可能导致小数值差异；但 DeMe 官方环境与本地均使用 PyTorch-FID 0.3.0，这不足以单独解释约 7–9 FID 差距。[PyTorch-FID 实现说明](https://github.com/mseitzer/pytorch-fid)

预训练模型为 Google `google/ddpm-cifar10-32` revision `267b167dc01f0e4e61923ea244e8b988f84deb80`，权重文件 SHA256 `1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f`；官方 DeMe README 也指定该 Google 模型。论文没有发布权重 hash，因此本地文件与论文运行文件逐字节相同仍无法证实。[DeMe 官方模型列表](https://github.com/MqLeet/DeMe#prepare-the-pretrained-model-an-example-on-lsun-church)

确认到一项训练方法差异：本地 `--add_lora_layer` 路径冻结了预训练 U-Net，只训练 491,520 个 adapter 参数；公开 DeMe trainer 的冻结循环处于注释状态，optimizer 接收整个 `model.parameters()`。所以本地 DeMe 是真实的 adapter-only 对照，不能称为论文完整微调复现。这很可能影响训练后的 DeMe FID，但不能解释**未经微调的 raw DDPM** 也比论文高 `8.94353`。reference、uint8 转换和 FID 包未显示足以解释该差距的已证实错误；精确采样实现或其他未公开设置的贡献仍为 **UNKNOWN**，不归因于单一根因。

结论：本地结果足以作为固定本地协议下的内部 adapter-only DeMe 对照；与论文的采样步数、样本数和 FID 包大体对齐，但训练更新范围和 reference provenance 未完全锁定。因此将本地 10.49 与论文 3.51 作数值对照可以描述差距，不应称作严格复现结果。Equal/Skew horizon 的 FID-50K paired bootstrap 与抽样边界另见 `MA_BA_EXPLORATION.md`。
