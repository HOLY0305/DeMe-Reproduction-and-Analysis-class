# DeMe 项目总归档索引（P0–P13）

归档时间：2026-11-16（UTC）。项目服务器侧科研实验已结束；本目录只整理既有代码、模型身份、日志和评估记录。

## 阅读顺序

1. [项目概况与研究目标](01_PROJECT_OVERVIEW_AND_GOALS.md)
2. [P0–P13 时间线](02_FULL_PROJECT_TIMELINE_P0_P13.md)
3. [论文、代码和模型来源](03_PAPER_CODE_AND_MODEL_PROVENANCE.md)
4. [Full DeMe 技术实现](04_FULL_DEME_TECHNICAL_IMPLEMENTATION.md)
5. [训练与采样协议](05_TRAINING_AND_SAMPLING_PROTOCOLS.md)
6. [实验总表与原始结果](06_ALL_EXPERIMENTS_AND_RESULTS.md)
7. [基座、合并尺度和 sampler 敏感性](07_BASE_AND_SAMPLER_SENSITIVITY.md)
8. [Pooled 与 L2-SP 研究](08_POOLED_AND_L2SP_STUDIES.md)
9. [工程问题和修复记录](09_ENGINEERING_ISSUES_AND_FIXES.md)
10. [算力与资产登记](10_COMPUTE_COST_AND_ASSET_REGISTRY.md)
11. [历史成功入口复现说明](11_REPRODUCIBILITY_GUIDE.md)
12. [结论、证据边界与限制](12_FINAL_RESEARCH_FINDINGS_AND_LIMITATIONS.md)
13. [交接给本机 Work 的说明](13_WORK_HANDOFF_GUIDE.md)

ZIP用户可先阅读 [`README.md`](README.md) 查看解压后的阅读顺序。

## 机器可读记录

- `data/all_experiments.csv` / `.json`：133 条带实际 FID 值的评估事件；区分正式 50K、5K/4,992 探索和 256 张方向性探针。数值取自原始评估 JSON，另有 2 条 P5 horizon 50K 结果来自汇总 JSON 的嵌套记录；P8 EMA Raw P50 作为历史锚点单独纳入。
- `data/fid_master_matrix.csv`：主要 Raw、Full DeMe、Pooled、L2-SP 与合并系数结果矩阵；未测单元为空。
- `data/fid_comparisons.csv`：同协议点估计差值和适用解释。
- `data/training_costs.csv`：可信训练耗时及每个评估 JSON 可取到的生成/FID 时间、显存字段。
- `data/model_checkpoint_registry.json`：122 个登记条目，涵盖模型基座、数据、reference、分支 checkpoint 和被评估合并模型；条目数不等于独立训练模型数。
- `data/source_code_registry.csv` / `.json`：归档脚本副本与原路径、SHA256。
- `data/artifact_evidence_registry.csv`：压缩包内轻量证据文件索引。
- `data/project_manifest.json`：记录 27 条 50K、103 条 5K/4,992 探索、3 条 256 张方向探针、20 个代码副本、259 份轻量证据文件，以及历史证据缺口。

## 证据等级

- `evidence/raw_results/` 保留实际评估 JSON 副本；每行同时给出原 Linux 绝对路径。
- `evidence/run_records/` 保留配置、命令、status、模型/数据 manifest、噪声 bank 核验、采样审计和选定诊断 JSON。
- `evidence/historical_reports/` 原样复制关键阶段报告。报告是解释和路径导航，不替代其引用的原始 JSON、status 或日志。
- `code/` 只放项目必要的本地补丁、训练 overlay、合并/采样脚本；不复制第三方完整仓库或虚拟环境。
- 所有完整模型、训练 checkpoint、FID 图像和大 feature cache 保留在服务器原始目录，未放进 ZIP。

## 外部来源

- DeMe 论文：<https://arxiv.org/html/2410.06664v2>
- 官方仓库：<https://github.com/MqLeet/DeMe>
- 固定仓库 commit：`13d74a81b73706ec1dfea8c0ad08f395acba24f3`
- CIFAR 预训练模型：<https://huggingface.co/google/ddpm-cifar10-32>

## 可信度与缺口

P05/P06/P06R/P06G 有真实工程审计资料；P7–P13 的模型训练和主要 FID 有结构化结果及配置。P0–P4 每个编号对应的最初对话和独立归档不齐全，时间线明确保留为“历史记录不完整”，没有按后续结果倒推当时做过什么。EMA 与 non-EMA 基座没有被证明是同一训练时点的一对权重；论文的 CIFAR projection 层位、FID reference 和原始 4.42 的具体执行协议仍未完全公开。

本归档生成器 `scripts/generate_machine_records.py` 只复制和整理文件、解析 JSON、登记数值；其 `project_manifest.json` 明确记录未执行训练或 FID。`scripts/build_master_archive.sh` 仅封装归档目录并计算SHA256。
