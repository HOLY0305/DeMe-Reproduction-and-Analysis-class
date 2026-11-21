# P50 FID-50K 结果

| 模型 | FID-50K | 与 P11 差值 |
|---|---:|---:|
| P11 原始 DeMe s=0.5（既有） | 5.408982766483007 | — |
| P19 A 最终 EMA | 6.952119866457963 | +1.543137099974956 |
| P19 B 最终 EMA | 6.999024068164772 | +1.590041301681765 |

`B−A=+0.046904201706809`。严格双重改善判据：`FID_B < FID_A` 且 `FID_B < 5.408982766483007`，结果 **DUAL_IMPROVEMENT_NOT_OBSERVED**。A/B 均只对 step-2000 EMA 调用一次 P50 FID-50K；每组 50,000 张、3,125 批×16，噪声 bank 均与 P11 逐批匹配 3,125/3,125。采样为 leading 50-step DDIM、eta=0，seed=`20261024+batch_index`，root EMA scheduler、历史 reference SHA 和 pytorch-fid 0.3.0。

原始评估 JSON、noise hashes、配对表和样本逐图 SHA manifest 位于 `runs/evaluation/A_EMA`、`runs/evaluation/B_EMA`；没有额外重测 P11、raw 或其他 seed。
