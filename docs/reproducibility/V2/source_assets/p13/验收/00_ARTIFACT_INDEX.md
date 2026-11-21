# P13 验收索引

**状态：P13 全部完成。** 四支训练、固定合并及三项 FID-50K 均已完成。Equal/P50=`6.958768`，scale0.5/P50=`5.840133`，Equal/P100-corrected=`5.714433`。固定 λ=1e-6 的 L2-SP 明显缩小 Task Vector，但未超过同系数原 DeMe；本轮不再追加训练。

| 文件 | 内容 |
|---|---|
| [01_L2SP_METHOD_AND_IMPLEMENTATION.md](01_L2SP_METHOD_AND_IMPLEMENTATION.md) | 固定 λ=1e-6 的目标、锚定对象、代码 overlay、200-update 预检与创新性边界 |
| [02_L2SP_TRAINING_EVIDENCE.md](02_L2SP_TRAINING_EVIDENCE.md) | 四分支正式训练配置、预检、更新数、参数位移、日志与资源记录 |
| [03_L2SP_FID50K_COMPARISON.md](03_L2SP_FID50K_COMPARISON.md) | 两项 P50 与一项 corrected P100 的正式 50K FID 及配对核验 |
| [04_FINAL_COURSE_RESEARCH_DECISION.md](04_FINAL_COURSE_RESEARCH_DECISION.md) | 方法效果与课程项目结论 |

## 核心原始证据

- [预检 JSON](../runs/preflight_b0/preflight_result.json)、[预检状态](../runs/preflight_b0/status.txt)、[阶段一日志](../runs/preflight_b0/phase1.log)、[阶段二日志](../runs/preflight_b0/phase2.log)
- [正式配置](../runs/formal_l2sp_baseline/run_config.txt)、[源码/基座/数据哈希清单](../runs/formal_l2sp_baseline/source_sha256.txt)
- [B0 命令](../runs/formal_l2sp_baseline/branch_00/command.txt)、[B0 状态](../runs/formal_l2sp_baseline/branch_00/status.txt)、[B0 训练日志](../runs/formal_l2sp_baseline/branch_00/train.log)
- [四支总状态](../runs/formal_l2sp_baseline/status.txt)、[P13 合并注册表](../runs/merged_models/merge_registry.json)、[评估序列日志](../runs/evaluation_sequence.log)、[脚本修复记录](../runs/evaluation_recovery_notes.txt)
- [P50 初始噪声 bank 配对核验](../runs/noise_bank_comparison_p50.json)
- [P100 corrected 初始噪声 bank 配对核验](../runs/noise_bank_comparison_p100_corrected.json)
- [精简验收 ZIP](../DEME_L2SP_TRAINING_P13_验收.zip)（文档、脚本、小型证据与训练日志；不含大型 checkpoint/PNG）
- [正式训练器 overlay](../scripts/train_l2sp_deme.py)、[四支顺序启动脚本](../scripts/run_l2sp_formal.sh)
- [固定合并脚本](../scripts/merge_l2sp_experts.py)、[固定 FID 评估器](../scripts/evaluate_l2sp_50k.py)、[评估顺序脚本](../scripts/run_l2sp_evaluation_sequence.sh)

大型 checkpoint 与生成图像保留在 `runs/formal_l2sp_baseline/` 下，不复制到验收文档目录。

## 当前结论

200-update B0 预检、四支各 20K 训练、两个合并候选和三项固定 FID 已全部完成。三项新 FID 均使用同一 CIFAR reference（SHA256 `c19ce14b…fe6043`）、pytorch-fid 0.3.0、50K 样本及历史匹配噪声 bank；P100 corrected 的 100 个转移均通过相邻 timestep 检查。L2-SP 参数锚定真实生效并将四个专家 Task Vector 范数压至 P10 的约 19%–29%，但 P50/P100 均未改善同系数原 DeMe。具体结果及课程判断见 [04_FINAL_COURSE_RESEARCH_DECISION.md](04_FINAL_COURSE_RESEARCH_DECISION.md)。
