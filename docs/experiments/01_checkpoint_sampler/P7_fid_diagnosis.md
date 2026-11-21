# FID 差距：原因证据与最终建议

## 最终判断

**当前没有证据证明采样器/步数可以解释 13.363528 与论文 4.42 的主要差距。**它们可能解释一部分，但本次 256 样本探针不能作数量归因。严格说，13.363528 是固定 Google Hub snapshot、50-step DDIM、CIFAR train reference、PyTorch-FID 0.3.0 下的可信本地 FID-50K；4.42 的精确权重与逐行 FID 协议仍未公开到足以独立复算。

最有依据的候选差异是权重版本/EMA 状态：本地使用已固定哈希的 `google/ddpm-cifar10-32` Hub checkpoint；Hugging Face Discussion #10 的 Diffusers 维护者称该快照为 non-EMA，并链接另一官方 EMA 转换权重的 100-step DDIM 50K FID 报告 4.5。这个证据使 EMA 成为值得向作者确认的模型来源差异，**但不证明它就是 DeMe Table 1 的 4.42 来源**。

## A–F 逐项回答

### A. 当前 Full DeMe 是否来自真正的官方 DeMe 仓库？

是。锁定 commit 的官方归档经过 SHA256 检查，405/405 源码文件匹配原始清单。训练目标、分支采样、Consistency Loss、Projection 思路和 Task Vector 合并公式均能在官方源码中定位。正式训练并非“另写一个同名算法”：实际运行入口、分支命令、四个最终 checkpoint 和合并公式都有本地日志及哈希记录。

### B. 哪些内容不是作者原始实现？

1. CIFAR 专用动态 9 层 Projection 取代上游 U-Net 中为 LSUN 256 特征写死的 13 层结构；论文参数量 36.80M，本地为 36.237827M。官方来源没有公布足以定案的 CIFAR 插入层清单。
2. Full-finetune Python overlay、精确 optimizer-step 计数、scheduler 步数、seed/DataLoader generator、恢复和参数差分检查均为本地改造。核心 Loss、sampling 和 branch 逻辑保留。
3. Merge 系数搜索的候选空间及选中系数由本地评估器定义。论文只说明 grid search，没有公开完整 CIFAR 系数网格。
4. FID 使用本地 pyfid 0.3.0 和缓存 CIFAR-train stats；公开论文没给出 reference stats 文件 hash、Inception 权重/前处理的逐项清单。
5. 正式运行 manifest 漏掉 patched U-Net 和 shell launcher 的历史 hash。这是实际存在的溯源缺口，不能用当前文件 hash 假装补成运行时证明。

### C. 原始 DDPM FID 差距中，采样器和步数能解释多少？

无法量化，也没有证据支持“主要由采样协议导致”。本地 50-step DDIM 的 50K FID 是 13.363528；同一模型的配对 256 样本探针里，100-step DDIM FID-256 为 92.112、50-step 为 95.424、1000-step ancestral 为 96.632。小样本 FID 的差分不稳定，不能外推到 50K。它至多提示 50→100 步可能改善点估计；它没有显示 ancestral 1000-step 在该权重上更好。

DeMe 论文整体实验设置说 DDPM 用 50-step DDIM，但 `Before-finetuning [15] = 4.42` 引用 Ho et al.，而 Ho 论文报告 3.17。表格没有逐行确认 4.42 的 model file、EMA 状态、精确采样器及评估实现，所以无法确定 4.42 是作者用统一 50-step 协议新测、还是另一来源/配置的 baseline。不能从这处含糊点推出 sampler 已解释 8.94 分差距。

外部同类数据提供边界性旁证：HF Discussion 中 100-step DDIM / 50K 的报告 FID 11.214，比本地 13.36 好，但仍远高于 4.42；同一讨论的 EMA 转换 checkpoint 100-step /50K 报告 FID 4.5。两条都是非受控社区结果，不应做因果差值。

### D. 是否还有模型版本或 FID 实现差异证据？

- **模型快照：有。**本地固定 revision 与两个权重文件 SHA256 已记录；公开讨论称 Hub 权重非 EMA，并展示单独 EMA checkpoint 的明显不同报告。DeMe 4.42 使用的 checkpoint hash 未知，因此这是最具体的待核差异。
- **FID reference：差异基本排除为主要根因。**本地换用先前核查的官方发布 CIFAR stats 重算同一批 50K 图像，FID 从 13.363528 变为 13.366581，只差约 +0.003054。主评估使用 CIFAR-10 train 50K，与 Ho 论文明确说明以训练集计算 FID 相符；DeMe 的具体 stats 文件仍未知。
- **DDIM 实现：无发现明显数学/代码错误。**P3 固定噪声数值对照中，本地与官方 Diffusers DDIM 路径的初始 latent、UNet 第一步输出、第一步 scheduler 输出和最终 uint8 图像 hash 一致。该测试说明所测配置没有实现偏差，不代表论文作者当时的库版本与所有隐式参数完全相同。
- **FID 实现/预处理：仍 UNKNOWN。**本地清楚记录 pyfid 0.3.0、Inception pool3 2048D、PNG RGB32×32 和 CIFAR train reference；原论文没有公开足以证明相同的 Inception 实现、resize/归一化细节及 stats 文件 hash。尚无同一生成样本在两套 Inception/FID 实现下的对照结果。

### E. 是否需要修改 Full DeMe 网络并重训？

**不需要。**原始 DDPM 的 13.36 是未经 DeMe 训练的固定模型结果，不能归因于 Full DeMe Projection 或四支训练；修改 DeMe 结构不能修复 raw control 的评价差距。Full DeMe 的训练方法主体已实际运行，四个 checkpoint hash 与各自 COMPLETE 状态吻合；修改网络去追逐 4.42 只会新增一个不可归因变量。当前先锁定 FID 根因边界，不重训四支。

### F. 若仍未知，应向作者索取什么？

1. Table 1 `Before-finetuning = 4.42` 是作者重新评估还是引用的既有数值？对应的 base checkpoint 文件名/hash、是否 EMA、模型训练来源是什么？
2. 该行与 DeMe `Before/After Merge` 行分别使用的 sampler 名称、实际 timesteps 列表、步数、eta/variance、clip、beta schedule 和 prediction type 是什么？是否都按同一套 50-step DDIM 评估？
3. 50K FID 的真实图像 split、reference stats 文件及 SHA256，Inception/FID 库版本、图像 resize/值域/转换与随机种子是什么？
4. CIFAR 的 Projection 实际插入块位置、通道表、层数/参数量，以及公开 36.80M 计数包含的模块是什么？若可分享 CIFAR base、四支及 merged EMA checkpoint/hash 与系数，能直接闭合版本对照。

## 下一步建议

不再动 Full DeMe 结构，也不重复 50-step FID。先向论文作者/项目仓库确认 4.42 的 checkpoint/EMA 与 sampler；同时通过可获得的原始官方 EMA CIFAR checkpoint 做一组固定协议 50K raw control（同本地 reference、同 pyfid、同 seed 方案），即可区分“当前 Google Hub 权重版本”与“采样器/评估实现”两个候选中的权重因素。只有获得 EMA 权重且其来源 hash 可验证时，才执行这项额外评估；它不需要重训 DeMe。

如果拿不到作者回复或 EMA 文件，本轮应把论文 FID 差距标为 **未能定位的 checkpoint/协议差异**，保留本地 13.363528 作为固定协议对照，不用它否定 Full DeMe 的本地相对改进，也不把本地结果称为严格数值复现。

## 证据索引

- 采样方案对照与 timestep/配置：`sampling_probe/protocol_comparison_summary.json`
- 原始运行日志、命令、生成样本：`sampling_probe/run.log`、`sampling_probe/command.txt`、`sampling_probe/samples_*_256/`
- DeMe 代码哈希与历史运行清单核查：`evidence/source_and_run_hash_audit.json`
- 四支 checkpoint 状态哈希核对：`evidence/branch_checkpoint_hash_audit.json`
- Full branch 对初始模型的参数差分：`evidence/checkpoint_vs_base_diff.json`
- 训练日志简摘及 LR=0 warmup 解释：`evidence/training_key_log_excerpt.json`
- 原始 DDPM 50K FID：`evidence/raw_ddpm_50k_result.json`

## 文献来源

- [DeMe CVPR 2025 / arXiv v2](https://arxiv.org/html/2410.06664v2)：Table 1 的 4.42/3.51、引用 [15] 及 50-step DDIM / 50K 实验设置。
- [Ho, Jain, Abbeel, Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)：原始 CIFAR-10 FID 3.17；论文说明 FID 对训练集计算。
- [Google `ddpm-cifar10-32` model card](https://huggingface.co/google/ddpm-cifar10-32)：本地快照仓库及使用入口。
- [Hugging Face Discussion #10](https://huggingface.co/google/ddpm-cifar10-32/discussions/10)：non-EMA 维护者说明、EMA 转换模型的 4.5/100-step 报告、`Mqleet` 账号 2024-06-19 的 11.21445/100-step 报告。账号身份未经认证。
- [Adaptive Time-Stepping Schedules for Diffusion Models](https://proceedings.mlr.press/v244/chen24c.html)：其表格标记 `DDIMs (Cosine schedule)`，FID 11.91/50 discretization points。
