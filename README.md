# DeMe 正式科研工程工作区（P0–P20）

最后整合日期：2026-11-21。源目录 F:\CLASS\生成式\验收 只读保留。课堂 PPT 素材位于 F:\CLASS\生成式\ppt_workspcae。

## 阅读顺序
1. docs/01_research_narrative/叙事逻辑_用户修订原稿.md：用户原稿，未更改。
2. docs/02_EVIDENCE_CHAIN.md：研究问题与证据链。
3. docs/03_EXPERIMENT_INDEX.md：真实 P0–P20 实验索引。
4. docs/08_FINAL_RESEARCH_STATUS.md：全项目当前结论及缺口。
5. docs/reproducibility/V2/REPRO_RUNBOOK.md：服务器真实运行代码与命令来源。
6. data/summary/selected_results.csv：含 P20 两个新系数的可编辑结果汇总。
7. audit/V2_integration/IMPORT_FILE_REGISTRY.csv：所有新拷贝的实际源路径、目标路径和 SHA256。

## 工程目录
- vendor：官方固定源码和本地 patched 版本。
- src/train、src/model、src/merge、src/evaluation：DeMe 核心训练、结构、合并及采样实现。
- src/historical：Google Full DeMe 与早期实际运行代码。
- src/methods：MA-BA、Pooled、L2-SP、Min-SNR、P17/P18/P19 专家蒸馏/诊断。
- configs/stages：按实验归档的实际配置。
- data/stages：各阶段原始 JSON/CSV；data/derived_features/ma_ba_update_matched 为三份可选大型 Inception 派生特征。
- evidence/stage_logs：训练/评估日志及失败记录。
- assets/paired_samples：112 张经 SHA256 核对的固定初始噪声生成图片。
- docs/experiments：各研究问题的详细报告，其中 08_p20_scale 是五点消融。
- docs/reproducibility/V2：运行手册、方法与源码映射、缺失及限制。
- provenance/P14_master_snapshot：原始 P14 归档。
- audit/V2_server_delta 和 audit/V2_integration：服务器覆盖审计和本地导入记录。
- reports：后续论文/PPT/图片输出位置。

## 核心事实
VainF EMA 四专家 P50，s=0/.25/.5/.75/1 五点 FID：
7.092783 / 5.775697 / 5.408983 / 5.675961 / 6.673130。预设网格最低 s=.5，并非连续全局最优。
本项目实际训练型扩展包含 MA-BA、L2-SP、Min-SNR 和合并后 Expert KD；另有 Pooled 与 Adapter-only 对照。相关负结果保持原样。

## 限制
P0–P4 原始逐步运行证据不完整；MA-BA seed20261032 只是部分跟进。完整训练权重、50K 图片全集和 CIFAR-10 全量训练数据未在此目录，模型路径与哈希在 audit/V2_server_delta/MANIFEST/MODEL_PACK_INDEX.csv。完整离线 GPU 复算须另备模型、环境和数据。
