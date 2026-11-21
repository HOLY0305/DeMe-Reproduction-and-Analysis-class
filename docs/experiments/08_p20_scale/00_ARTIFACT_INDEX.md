# DeMe-P20 最终验收索引

状态：**五点 P50 结果已完成（s=0.25 经单次技术补算）**。P20 首次 s=0.25 FID 的失败记录保留；本目录的 recovery invocation 是独立的一次授权补算。

## 主要文件

- `P20_FINAL_REPORT.md`：五点 FID、网格内最佳点、对照和结论边界。
- `data/p20_fid_scale_curve.csv` 与 `.json`：五点原始比较与相邻差值。
- `results/s025_fid_raw_result.json`、`results/s025_fid_invocation.json`：本次唯一补算的原始分数与调用记录。
- `data/s025_readonly_preflight.json`：50,000 张现有图片、batch artifact、噪声和模型身份核验。
- `evidence/original_s025_failure.json` 与 `evidence/original_s025_failed_invocation.json`：原失败记录的只读副本。
- `data/model_noise_identity_and_recovery_audit.json`：模型哈希、噪声配对与历史证据登记。
- `figures/p20_fid_vs_scale.png`：五点实测曲线。
- `package/DEME_P20_FINAL_ACCEPTANCE_20261121.zip` 与同名 `.sha256`：精简验收包及实际 SHA256。

原 P20 部分失败 ZIP 保留在 `deliverables/DEME_P20_MERGE_SCALE_ABLATION_FAIL_STOP_20261120.zip`，本验收目录内也有其字节级副本与 SHA 记录。ZIP 不含 50,000 张 PNG 或模型大文件。
