# DeMe 工程资产差量补全 V2

验收状态：**PARTIAL_DELTA_MISSING**。可获得资产已归档；P0–P4 原始运行记录不完整，MA-BA seed 20261032 后续仅部分执行。

本归档仅整理 P0–P20 历史资产，不是新实验。硬边界：0 新训练、0 新 FID、0 新生成图片、0 新算法实现；不改 P0–P20 原件，不启动 P21。

## 下载与导入

下载 `DEME_WORKSPACE_COMPLETION_V2_20261121_DELTA.zip` 到 Windows：`F:\CLASS\生成式\验收\1121\服务器补充资产_V2`，核对旁边 `.sha256` 后解压。将 ZIP 内 `code/`、`configs/`、`data/`、`docs/`、`logs/`、`sample_pairs/` 与 `MANIFEST/` 合并到 `F:\CLASS\生成式\workspace`。文件名和相对路径按 `MANIFEST/DELTA_FILES.csv` 对应；不可用 basename 覆盖同名旧版。

## 关键入口

- `MANIFEST/COVERAGE_MATRIX.csv`：P0–P20 阶段覆盖与状态。
- `MANIFEST/MODEL_PACK_INDEX.csv`：权重身份、路径、大小、SHA256；权重字节不在此 ZIP。
- `MANIFEST/ASSET_AUDIT.csv`：全部候选文件的真实服务器路径、SHA、复制/本地复用状态。
- `docs/EXPERIMENT_SOURCE_MAP.csv` 与 `docs/METHOD_IMPLEMENTATION_MAP.csv`：从结果回到源码/配置。
- `sample_pairs/samples_manifest.csv`：同 index 的既有 P50 生成图与 per-batch 初始噪声身份。
- `MANIFEST/MISSING_ASSETS.md`：剩余资产缺口及 PPT/GitHub/离线重跑影响。

P20 五点结果已本地完成，未列为 PENDING，也未再次打包。P10/P11 核心代码按用户提供的 SHA 清单复用。大型 MA-BA feature arrays 见可选大型 ZIP；主 DELTA 保持精简。

可选大型 MA-BA 派生特征另存于 `DEME_WORKSPACE_COMPLETION_V2_20261121_OPTIONAL_MABA_FEATURES.zip`。
