# DeMe P0–P20 最终研究状态

## 正式 P50 FID 结果
Google non-EMA Raw = 13.363528，Full DeMe Equal = 9.640909。
VainF EMA Raw = 7.092783475，Equal = 6.673130406。

同一 VainF EMA P10 四专家，P50 leading DDIM 50K：

| s | 每专家任务向量权重 | FID-50K |
|---:|---:|---:|
| 0 | 0 | 7.092783475037436 |
| 0.25 | 0.0625 | 5.775697082257238 |
| 0.5 | 0.125 | 5.408982766483007 |
| 0.75 | 0.1875 | 5.6759614238695235 |
| 1 | 0.25 | 6.673130405677625 |

五点最低 s=.5，不能外推到全局最优。corrected P100 的 s=.5 FID 4.488657 和 Equal 5.444441 是历史独立采样协议，不是 P20 新评估。

L2-SP s=.5 FID 5.840133，Min-SNR-5 s=.5 FID 5.496311；P17 Raw A=8.250585/B=8.099118；P19 stable EMA A=6.952120/B=6.999024。均未在当前设置下超过 DeMe s=.5。MA-BA 主 seed20261031 四臂完成，seed20261032 仅部分跟进。

## 科研叙事
初始复现数值差距 → 基座身份和采样协议 → 非均匀合并与整体尺度混杂 → 固定四专家五点缩放消融 → 训练型扩展与方法边界。按研究问题重组并不表示实际时间顺序完全如此。

## 资产定位
真实程序：src/train、src/historical、src/methods、src/merge。
配置/结果：configs/stages、data/stages、data/summary。
可复现说明：docs/reproducibility/V2/REPRO_RUNBOOK.md。
P20 原始报告：docs/experiments/08_p20_scale/P20_FINAL_REPORT.md。
相同输入 112 张图：assets/paired_samples；PPT 镜像在 ppt_workspcae/11_正式配对生成样例。
模型索引：audit/V2_server_delta/MANIFEST/MODEL_PACK_INDEX.csv。

## 工程界限
P0–P4 原始执行记录不完整，MA-BA seed20261032 未完成；正式权重和 50K PNG 全量未下载。本地材料适合课程 PPT/论文与历史代码审计，不宣称完全独立离线复算就绪。
