# 本机 Work：论文与演示交接说明

## 读文件优先级

1. `docs/01_research_narrative/叙事逻辑_用户修订原稿.md`：用户确认并亲自编辑的内容；原稿不允许自动覆盖。
2. `docs/02_EVIDENCE_CHAIN.md`：逐条研究问题与证据链，优先区分实验事实/机制假设。
3. `docs/03_EXPERIMENT_INDEX.md`：四条训练算法方向 + Adapter-only/Pooled + merge。
4. `data/summary/selected_results.csv`：统一图表数据。
5. `provenance/P14_master_snapshot/`：历史 P0–P13 详细原始记录；`docs/experiments/` 里有 P15/P17/P18/P19 补充报告。
6. docs/05_MISSING_ASSETS.md：最新缺口仅包括 P0–P4 运行记录不完整、MA-BA seed20261032 部分跟进及大模型/完整数据未下载；P20 已验收。

## 输出边界

- 论文初稿、参考文献和最终 6–8 页个人实验报告放 `reports/paper/`。
- 答辩 PPT、讲稿放 `reports/slides/`。
- 正式配对生成图已在 assets/paired_samples 内，PPT 镜像在 F:\CLASS\生成式\ppt_workspcae\11_正式配对生成样例；须根据 samples_manifest.csv 证明同初始噪声。
- `src/` 中代码是历史运行版本快照，要想做公开 GitHub，先确认第三方许可证、数据授权及敏感信息清洗，不要将服务器绝对路径、访问凭据公开。
- 报告主结果：Google non-EMA Full Equal、VainF EMA Equal、s=0.5 及完整 P20 五点曲线（最小 FID 5.408983），不混用 P100 legacy 与 corrected。
- 训练型修改（MA-BA、L2-SP、Min-SNR-5、KD）必须逐项报告匹配的原始 DeMe 对照与真实负结果；不能把后处理 scale 视作创新训练损失。
- 原论文数字 4.42/3.51 与本地 Raw/DeMe 不能作为严格 matched protocol 的模型比较。

## 下一步

课程论文与 PPT 可以使用现有正式资料；若要提交 GitHub，须检查源码许可证、配置与真实运行命令以及隐私/路径信息。后续模型权重按实际推理需求另行下载，不应自动追加新实验。


## 2026-11-21 V2 增量说明
MA-BA、P18、P19 真实源码与实验结果、P20 五点结果已补齐到 workspace，112 张正式同噪声样例位于 assets/paired_samples。P0–P4 部分历史记录、MA-BA seed20261032 以及完整权重仍保留缺口。以 docs/08_FINAL_RESEARCH_STATUS.md 为最新状态。
