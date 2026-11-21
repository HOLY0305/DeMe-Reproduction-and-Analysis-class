# 实验索引：真实执行时间线 × 论文研究问题

注意：编号只是历史任务 ID，不应冒充完整预注册实验。正式训练、FID-50K、5K 探索、诊断和纯归档应分开记载。

| 阶段 | 研究内容 | 科研性质 | 本地入口 |
|---|---|---|---|
| P0–P06 | 选题、源码合同、环境、GPU 执行链路 | 工程准备，不记为生成质量成绩 | `provenance/P14_master_snapshot/02_FULL_PROJECT_TIMELINE_P0_P13.md` |
| 初期 Adapter-only | 只训练 Channel Projection，约 0.49M 参数 | 微调范围对照；FID 10.487937 | `src/methods/adapter_only/`、P14 实验总表 |
| MA-BA（10/23–10/28） | Static Skew、Local-loss、Merge-aware 动态预算 | 训练方法探索，未表现出稳定优势 | `docs/experiments/03_ma_ba/` |
| Full Google DeMe | 四专家各 20K，全 U-Net + 9 Projection | 论文方法的 CIFAR 适配复现，Equal P50 9.640909 | `docs/experiments/00_reproduction/`、`src/train/` |
| P5 merge controls | Scale-matched 与 B0-off-normalized | 区分专家选择 vs 合并总尺度 | `docs/experiments/02_merging/`、P14 Raw results |
| P7–P9 | FID 差距诊断、VainF EMA 导入、P100 采样 | 检查点/采样协议敏感性 | `docs/experiments/01_checkpoint_sampler/` |
| P10 | VainF EMA 四专家各 20K，Equal P50 6.673130 | 第二套公开基座正式 Full DeMe | P14 P10 原始训练登记 |
| P11 | global scale s=0.5 P50 5.408983；P100 scheduler 修正 | 合并敏感性 + 采样协议审计 | `docs/experiments/02_merging/` |
| P12 | Pooled 80K continuous Student | 专家拆分的控制对照，FID 8.031946 | `docs/experiments/04_pooled/`、`src/methods/pooled/` |
| P13 | L2-SP-DeMe 4×20K | 正则化训练扩展，same-scale s.5 FID 5.840133 | `docs/experiments/05_l2sp/`、`src/methods/l2sp/` |
| P14 | 归档 P0–P13 | 原始总证据归档 | `provenance/P14_master_snapshot/` |
| P15 | Min-SNR-5-DeMe 4×20K + corrected P100 | 训练损失重加权，same-scale FID 5.496311 | `docs/experiments/06_minsnr/`、`src/methods/minsnr_p15/` |
| P16 | 专家 MSE gate，只有 B3 满足预筛选 | 无正式训练，不是失败 KD 结论 | `docs/experiments/07_expert_kd/P16_gate.md` |
| P17 | Raw Student A/B 各 2K + 两次 FID | 合并后继续微调 + KD；A=8.250585、B=8.099118 | `docs/experiments/07_expert_kd/P17_*.md`、`src/methods/p16_p17_mixed/` |
| P18 | 训练退化根因诊断，0 新训练和 FID | 只读诊断，未分离唯一因果根因 | `docs/experiments/07_expert_kd/P18_*.md` |
| P19 | 带 EMA/base consistency 的 A/B 各 2K | 稳定化训练对照；A=6.952120、B=6.999024 | `docs/experiments/07_expert_kd/P19_*.md`；**原始训练脚本/机器 JSON 待服务器补充** |
| P20 | VainF EMA 同四专家 s=0/.25/.5/.75/1 | 已完成：FID 7.0928 / 5.7757 / 5.4090 / 5.6760 / 6.6731；无新训练 | docs/experiments/08_p20_scale/ |

## 正式训练方向如何归类

**探索新增训练方法四类：** MA-BA、L2-SP、Min-SNR-5、合并后专家 KD。**机制对照：** Adapter-only、Pooled。**训练后策略：** Task Vector nonuniform/scale；不是另一种训练算法。

P10 两套基座是 Google non-EMA 与 VainF EMA；后一套是从 VainF 公开权重转换的模型，不是第三种新来源。原论文 Table 1 相应基座的具体 checkpoint 不可与当前公开模型直接断言相同。

L2-SP、Min-SNR-5 的 same-scale 对比比“某改进模型 vs 原始 Equal”的混合归因更可信。P19 与 P17 同时改变多项共同训练保护设置，不能由跨阶段差值确定某一保护机制的单独因果作用。

**审计原件：** `provenance/P14_master_snapshot/data/all_experiments.csv`（133 行历史评估记录），P15 `data/source_p15/p15_results.csv`，P16/P17 `data/source_p16_p17_mixed/`，P19 本地报告，P20 待纳入。不得把本页当作已下载所有大模型权重的证明。
