# 仍缺失、未归档或有边界的资产

## 已确认缺口

- **P0–P4 早期运行记录不完整**：P14/master timeline 对早期记录已有明确说明；现有后续综述不能替代原始命令、配置、逐支状态或结果 JSON。其影响：无法做完整的 P0–P4 逐步审计或离线复跑；对 PPT 可按“早期过程记录不完整”标注，不应补写缺失执行事实。
- **MA-BA seed 20261032 是未完成的部分跟进**：主 seed 20261031 四臂已完成并留存；后续两臂只达到部分 common-prefix/branch 状态，不能作为完成的复现实验或与主四臂并列结论。
- **模型 checkpoint 字节未打包**：`MODEL_PACK_INDEX.csv` 列有实际路径、注册 SHA/文件 SHA 和大小。按本任务书，GPU 权重、optimizer 与全量 50K PNG 不进入主 DELTA。离线重新采样需要另行取得所列权重、CIFAR-10、评估 reference、环境和 GPU。
- **P20**：五点最终表和验收 ZIP 已本地持有，不是待办；本 DELTA 仅传入以 SHA 核验确属本地缺失的原始 runner/config/source。
- **P10/P11 核心代码**：依照本地 SHA 清单复用，不重复发送。P14 source registry 的逐项本地哈希核验见 `P14_SOURCE_REGISTRY_LOCAL_CHECK.csv`。
- **50K 生成图像全集与训练 CIFAR-10**未打包。课堂配对样例仅从既有正式 P50 目录复制 index 0–15；`samples_manifest.csv` 记录每张图来源和 common-batch noise hash。
- **可选大型 MA-BA feature arrays**单独提供，不在主 ZIP 内；其三项路径和 SHA 在 `OPTIONAL_LARGE_DATA_MANIFEST.csv`。

## 影响判定

- **PPT**：可使用已核验的配对生成样图和已有结果图表；若 `sample_pairs/SAMPLE_PAIR_STATUS.json` 对某组标为 `NOT_AVAILABLE`，该组不应加入 PPT。
- **课程 GitHub**：可提交差量内源码、配置、结果证据和运行说明；需在仓库文档中注明 P0–P4 证据不完整及 seed32 跟进未完成。
- **离线重新生成/重评**：仅凭本 DELTA 不足以运行完整项目，因为未打包模型权重、CIFAR-10、完整环境镜像及大规模中间产物；索引路径/哈希可用于按需补齐。

## 仍待后续独立授权的事

无实验续跑或研究阶段建议。本次交接已停止在归档范围内。
