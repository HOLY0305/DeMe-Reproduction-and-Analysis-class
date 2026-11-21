# DeMe Baseline：结论与复核路径

## 当前结论

四个全参数训练分支各完成 20K updates。等权 `[.25,.25,.25,.25]` 的 50K FID 为 **9.640909**。修正并完成局部 5K 合并系数搜索后，胜出权重 `[0,.25,.25,.25]` 的独立 FID-50K 为 **9.237117**，低 `0.403793`（4.19%）。相对本地 raw DDPM `13.363528` 低 `4.126411`；相对历史 adapter-only `10.487937` 低 `1.250821`（11.93%）。Adapter-only 与全参数运行的参数范围、scheduler 与 seed 记录有差异，不能单独归因于参数范围。Refined 50K 是在 38 个 5K 候选中筛选后重新评估的结果，仍是单模型/单种子的点估计。

固定 CIFAR 补丁仍有已确认的论文结构差异：9 个 channel-wise projection，总参数 36.24M；论文表格为 36.80M。论文逐层 CIFAR projection 配置及完整 FID reference/preprocessing 细节未公开到足以确认完全对齐。因此应表述为“固定 CIFAR patch 上的 DeMe full-finetune baseline”，不能声称已经无差异复现论文，也不应通过任意改评估参数去逼近论文 FID 3.51。

## 可复核产物

- 训练命令：`scripts/run_full_finetune_baseline.sh`
- 正式运行目录：`runs/formal_full_finetune_20261028/`
- 每支状态、配置、checkpoint 与日志：`runs/formal_full_finetune_20261028/branch_00` 至 `branch_03`
- 原始 50K 结果、权重 hash、reference 和 samples 路径：`runs/formal_full_finetune_20261028/evaluation/final_fid.json`
- 局部搜索后 50K 结果：`runs/formal_full_finetune_20261028/evaluation/final_fid_refined.json`
- 局部候选明细及选择记录：`runs/formal_full_finetune_20261028/evaluation/fine_refinement_summary.json`
- 四分支 checkpoint 汇总合并权重：`runs/formal_full_finetune_20261028/evaluation/final_merge/`
- 局部搜索胜出合并权重：`runs/formal_full_finetune_20261028/evaluation/final_merge_refined/`

局部搜索已完成 38 个 5K 候选和胜出点的独立 50K 评估；原始等权 `final_fid.json`、merge 权重与 50K 样本均未覆盖。正式全参数四支训练与质量评估已完成，当前没有待启动的训练任务。后续若开展论文级数值对照，应先获得作者确认的 CIFAR projection 结构及 FID reference/预处理协议，再据此固定协议复测，而非重训当前已完成分支。
