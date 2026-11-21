# 原论文复现收口：来源、FID 与 Projection

## 结论

本地已经完成四分支、全 U-Net 更新的 DeMe 训练、Task Vector 合并和 50K FID。可靠的本地最佳值是 **FID-50K 9.237117**。应将其称为 **“Full-finetuning DeMe with CIFAR-adapted projection implementation”**。它是真实、可复核的本地 Baseline，但不能称为与论文无差异的严格复现：公开资料没有给出可确认的 CIFAR projection 层位/通道配置，也没有完整发布 4.42、3.51 的权重和 FID reference provenance；本地 raw DDPM 与论文 4.42 的大差距仍未定位。

本轮只复用了论文、源码、JSON、日志和已有图像；未训练新分支，也未生成新图像。

## 1. 论文的 4.42 与 3.51 从哪里来

| 数值 | 可确认事实 | 尚不能确认 |
|---|---|---|
| **4.42**，Table 1 `Before-finetuning` | DeMe 论文该行标注引用 Ho et al. (2020) [15]。Ho 的 DDPM 论文和 Google `google/ddpm-cifar10-32` 模型卡报告 CIFAR-10 FID **3.17**。DeMe 实现细节另外称 DDPM 使用 50-step DDIM，并用 FID-50K；官方仓库把 `google/ddpm-cifar10-32` 列为 CIFAR 预训练模型。 | 论文没有说明 4.42 是直接摘自 Ho，还是作者对 Google checkpoint 在 DeMe 协议下重新评估；没有给 4.42 对应的模型 revision/hash、精度、逐项采样设置及 FID stats。论文的一般 50-step 描述与重新评估的解释相容，但不构成 row-specific 证明。**结论：4.42 的实际权重和完整评估来源 UNKNOWN；很可能是 DeMe 协议下的重新评估，属推断。** |
| **3.51**，Table 1 `DeMe (After Merge)` | 这是 DeMe 作者报告的 CIFAR-10 合并模型 FID；论文设定每支 20K、四支、FID-50K，并称用每候选 5K 图像作系数网格搜索。 | 论文未公开足以逐项重建分数的 CIFAR reference stats/预处理、最终 CIFAR 权重或 checkpoint hash、精确候选网格与最终系数。官方仓库公开说明了预训练模型和评估入口，但 README 展示的预合并权重是 LSUN-Church，未找到可核验的 CIFAR DeMe checkpoint。**3.51 可作为论文报告结果，精确协议身份仍不完整。** |

来源：DeMe 主文的 Table 1、评估段与 Implementation Details；其参考文献 [15] 是 Ho et al.；官方 DeMe README；Ho 论文和 Google 模型卡。论文文字对 projection 的定义是 identity 初始化的 `C×C` 通道映射，未列 CIFAR 逐层配置。[DeMe 主文](https://arxiv.org/html/2410.06664v2) · [DeMe 官方仓库](https://github.com/MqLeet/DeMe/tree/13d74a81b73706ec1dfea8c0ad08f395acba24f3) · [Ho et al., DDPM](https://arxiv.org/abs/2006.11239) · [Google CIFAR DDPM 模型卡](https://huggingface.co/google/ddpm-cifar10-32)

值得明确的一点：DeMe Table 1 的 4.42 引用了报告 3.17 的原始 DDPM 工作。因此表格脚注不能证明 4.42 就是原论文的原始 1000-step DDPM 分数，也不能证明它对应特定 Google 文件。50-step DDIM 可能解释 3.17 与 4.42 的差异方向，但这不能解释本地的 13.36，也不是已证实的单一原因。

## 2. 本地 raw DDPM FID 差距

本地 raw `google/ddpm-cifar10-32` 的 FID-50K 是 **13.363528**。此前 P3 已经完成而本轮复用的检查：

- 固定模型快照为 `267b167dc01f0e4e61923ea244e8b988f84deb80`；`.bin` 和 `.safetensors` 的 328 个张量相同。
- 同一初始噪声和推理精度下，本地 DDIM 路径与官方 Diffusers DDIM pipeline 的初始 latent、首步 U-Net 输出、首步 scheduler 输出及最终 uint8 图像哈希匹配；没有发现已证实的采样更新错误。
- 本地 scheduler 为 1000-step linear beta、epsilon prediction、50-step DDIM、`eta=0`；本地 50K raw 评估是 FP32。官方 DeMe 采样入口用 FP16。单图 FP32/FP16 像素最大差为 1、平均差约 0.171；未做 50K 精度对照，影响大小 UNKNOWN。
- 使用官方仓库随附 CIFAR FID stats 重算同一批 raw 图像后，FID 从 13.363528 变为 13.366581（+0.003054）。本地 stats 来自 CIFAR-10 train 50K；官方 stats 文件未标明 split 和 preprocessing。reference stats 不足以解释 8.94 的差距。
- 本地生成转 RGB/uint8/PIL 路径已核对；本地使用 `pytorch-fid==0.3.0` Inception pool3。论文未给足以重建其 feature preprocessing 与 reference split 的信息。

因此：**没有找到一个已证实、足以解释 13.36 对 4.42 差距的实现错误。根因仍 UNKNOWN。** 现有证据只排除了部分 sampler/reference 差异，不证明所有实现条件等价，也不支持为了逼近 4.42 而继续调参。完整记录见 [P3 DDPM FID diagnosis](../DEME_REPRO_ALIGNMENT_20261028/01_DDPM_FID_DIAGNOSIS.md)。

## 3. CIFAR Channel-wise Projection 的逐层核对

固定 CIFAR checkpoint 的 U-Net 配置为四个 `block_out_channels=[128,256,256,256]`，down/up 各四个 block。固定补丁的 `add_adapters()` 在每个不含 `skip_conv` 的 down/up block 输出后插入无 bias 的 `1×1 Conv2d(C,C)`，另在 mid 输出后插入一个；CIFAR 配置中实际为 4+1+4 个位置。投影初始化为 identity。它是 full-rank 的 channel projection，不是低秩 LoRA。

| 顺序 | 插入位置 | 通道 C | 参数 `C²` |
|---:|---|---:|---:|
| 1 | Down block 0 输出 | 128 | 16,384 |
| 2 | Down block 1 输出 | 256 | 65,536 |
| 3 | Down block 2 输出 | 256 | 65,536 |
| 4 | Down block 3 输出 | 256 | 65,536 |
| 5 | Mid block 输出 | 256 | 65,536 |
| 6 | Up block 0 输出 | 256 | 65,536 |
| 7 | Up block 1 输出 | 256 | 65,536 |
| 8 | Up block 2 输出 | 256 | 65,536 |
| 9 | Up block 3 输出 | 128 | 16,384 |
| **合计** | **9 层** |  | **491,520** |

结构来源：实际 full-run `config.json`、固定 `unet_2d.py` 的 `add_adapters` 与 forward 插入位置，以及 smoke 记录的逐层参数量。源码链接：[Projection 构造](../P06_20261020_01/source/patched/diffusers/models/unet_2d.py#L223) · [forward 插入](../P06_20261020_01/source/patched/diffusers/models/unet_2d.py#L309) · [实际 CIFAR config](../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_00/output/unet/config.json)

“13 层”来自固定训练器在未提供预训练模型 config 时采用的**六阶段默认 U-Net**：`[128,128,256,256,512,512]`，按 6 个 down + mid + 6 个 up 得到 13 个潜在插入位置，包含 512 通道。它不是 Google CIFAR 模型的结构。若把这套六阶段默认形状简单套在 CIFAR 上，参数形状和 forward block 均不匹配；即使按六阶段自身通道计算，13 个 `C×C` 投影也会是 1,638,400 参数，不能解释 CIFAR 表格中的 36.80M。

参数总量核对：

- 本地 CIFAR U-Net：35,746,307。
- 本地 9 个 projection：491,520。
- 本地 Full DeMe：36,237,827（36.24M）。
- 论文补充材料：DDPM 35.75M、DeMe 36.80M；表格两者差约 1.05M，本地差 562,173。
- 论文正文还称 projection 参数约占模型 1.06%；按表格 35.75M→36.80M，增量约为 2.94%，也与该比例不相符。它和层位缺失不能用四舍五入消解。

因此，公开证据不足以确定论文 CIFAR 的 projection 层位、通道和确切参数量，也没有找到 CIFAR 专用的公开层位表或 DeMe 权重。本地保留实测且可运行的 9 层配置；不为了凑 36.80M 加层。该差异是复现限制，不代表发现了一个被证明遗漏的 projection。

## 4. Baseline 身份

**已实现且可核验：**四个 timestep 分支均由同一 Google CIFAR 预训练 checkpoint 初始化；每支 20K updates；保留 consistency loss、probabilistic sampling `p=0.4`、channel-wise projection 和原方法 Task Vector 合并公式；生成评估为 50K、50-step DDIM。

**必要适配或未对齐：**CIFAR projection 为本地实测 9 层；论文报告 36.80M，本地 36.24M；论文 FID stats/完整图像预处理没有公开到可证明等价；本地 raw FID 13.36 与论文 4.42 的原因未知。故最终身份是 **固定 CIFAR 补丁下的 Full-finetuning DeMe Baseline**，不是二元意义上的“完全复现/失败”。

## 5. 可选的作者确认

`04_AUTHOR_QUERY_DRAFT.md` 只准备了对 4.42 的模型/协议、CIFAR projection 层位与参数量、CIFAR 合并权重/系数的三项简短询问；未发送。作者回复不是当前结论或已有实验的前置条件。
