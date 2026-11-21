# P0.5 最终执行决定（原 P0 决策文件名）

这是原始双目标立项任务书要求的 `P0_FINAL_DECISION.md` 交付项之 P0.5 更新；不重做此前 P0 全量审计。此前主管状态为 `P0_ACCEPTED_WITH_BLOCKERS`，本轮状态为 `P0.5_DELIVERED_WITH_BLOCKERS`。

## Gate

- C-Line：`BLOCKED_NOT_PASSED`。CVPR 2025 DeMe 资格已确认；课程训练、独立改进、对照消融、6–8 页报告和展示未完成。
- R-Line：`NOT_PASSED`。MA-BA=`NOVELTY_UNRESOLVED`；没有训练或独立评测，未声称可录用。
- Source: pinned snapshot SHA 与哈希校验通过；完整 Git checkout blocked；仓库总许可 UNKNOWN。
- CPU contracts: 7 PASS / 5 SKIP；skipped 的 PyTorch/Accelerate contracts 不计通过。
- GPU: `GPU_ACCESS=BLOCKED`，`GPU_SMOKE=BLOCKED`；峰值显存、step time、full training wall-time 均 UNKNOWN。
- Backup project status: G03 / G01 在 P0.5 未重做或运行，保持此前定位，不在此阶段扩展路线。
- 正式训练: 0 次；实际数据/模型下载 0 GB。

## 决定

交付目录文件完整并提交主管独立验收。**停止在 P0.5，不启动 P1 或正式训练。** 是否补充 GPU 授权/环境并进入下一阶段，由主管决定。打包与校验见 `ARTIFACT_INDEX.md`、`SHA256SUMS.txt` 和最终报告。
