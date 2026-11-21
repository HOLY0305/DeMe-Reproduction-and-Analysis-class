# 实验总表、主要结果与证据路径

## 主要正式FIDs（低值较好）

| 基座/方法 | P50 leading 50K | P100 legacy 50K | P100 corrected 50K | 训练身份 |
|---|---:|---:|---:|---|
| Google non-EMA Raw | 13.363528 | 10.081825 | 未测 | 预训练原始权重 |
| Google non-EMA Adapter-only Equal | 10.487937 | 未测 | 未测 | 四支×20K；只训练9个Projection |
| Google non-EMA Full DeMe Equal | 9.640909 | 8.306068 | 未测 | 四支×20K，全U-Net+Projection |
| Google non-EMA Full DeMe selected `[0,.25,.25,.25]` | 9.237117 | 未测 | 未测 | 同Full专家，候选筛选后50K确认 |
| Google non-EMA scale-matched `.75` `[.1875]*4` | 9.151351 | 未测 | 未测 | P5新merge模型，未重训 |
| Google non-EMA B0-off normalized `[0,1/3,1/3,1/3]` | 9.863944 | 未测 | 未测 | P5新merge模型，未重训 |
| VainF EMA Raw | 7.092783 | 4.393660 | 5.610439 | P8/P9 EMA checkpoint |
| VainF EMA DeMe Equal | 6.673130 | 4.731531 | 5.444441 | P10四支×20K |
| VainF EMA DeMe scale=.5 `[.125]*4` | **5.408983** | 未测 | 未测 | P11固定scale后处理 |
| VainF EMA DeMe scale=.75 `[.1875]*4` | 未正式确认 | **4.264826** | 未测 | P11 legacy协议筛选后50K |
| VainF EMA Pooled DeMe-objective 80K | 8.031946 | 未测 | 6.798355 | P12一条单模型训练 |
| VainF EMA L2-SP-DeMe Equal | 6.958768 | 未测 | 5.714433 | P13四支×20K, λ=1e-6 |
| VainF EMA L2-SP-DeMe scale=.5 | 5.840133 | 未测 | 未测 | P13固定后处理scale |

数据来源为`data/fid_master_matrix.csv`及其可核验原始JSON副本。P100 corrected结果只填corrected列；P9/P10和P11 legacy值保留独立列。P11 corrected scale=.75仅有4,992探索结果，故不填正式50K。

## 原始文件覆盖

`data/all_experiments.csv/json`共有133行：包括原始Raw、Adapter-only、Full的merge网格候选、P5 static horizon/merge-control、MA-BA四臂、P8/P9 EMA Raw、P11 scale探索和确认、P12两项正式FID、P13三项正式FID及P7方向探针。每行带`stage`,`base_id`,`training_method`,`total_updates`,`merge_weights`,`sampling_protocol`,`sample_count`,`fid_value`,`result_json_path`,`checkpoint_sha256`,`evidence_status`等字段。原始JSON按原项目相对路径复制到`evidence/raw_results/`，在CSV有`notes`链接副本。

“实验条目”包含评估而非只包含模型训练。对候选merge文件，新的FID并不代表重新训练专家；表中`total_updates`反映继承模型训练预算或留空，不凭评估目录名推定实际优化更新。

## MA-BA数据

- P5静态horizon比较：Equal各10K更新/支，B2+2K、B0−2K的静态skew，四专家等权合并；独立50K seed20261026 FID Equal10.5218798584、Skew10.4707807807，差 −0.0510991。配对sample index的bootstrap95%区间约[−0.0821,−0.0174]，只条件于两个固定merge模型和固定reference。
- P10/历史在线四臂 seed20261031：Equal10.731214、fixed-skew10.748534、local-loss10.837488、merge-aware10.799407。其实际GPU-active预算不是严格相同；paired图像bootstrap不含训练seed方差。
- seed20261032的第二轮只记录了公共前缀早期更新后停止，没有最终FID，不能加入比较表。

## 搜索和探索结果

所有17个粗网格点、38个Full DeMe refine候选及P5/ P11候选以真实5K或4,992结果单独登记。候选最低值不是正式50K指标。P6 full model系数筛选后独立50K为9.237117；P5 scale matched 9.151351来自后来预先定义的结构化对照；不得拿5K低点替换。

## 数值差值速览

- Full non-EMA Equal 对本地Raw：`9.640909−13.363528=−3.722618`。
- Full non-EMA selected对Raw：`9.237117−13.363528=−4.126411`；candidate筛选限制适用。
- EMA DeMe Equal相对Raw：P50 `−0.419653`；P100 legacy `+0.337871`；P100 corrected `−0.165998`。
- EMA P50 scale.5相对Raw `−1.683801`，相对Equal `−1.264148`。
- Pooled对EMA Raw：P50 `+0.939163`，P100 corrected `+1.187916`；对DeMe Equal分别 `+1.358816`、`+1.353914`。
- L2-SP scale.5对原DeMe scale.5 P50 `+0.431150`；Equal P50对原Equal `+0.285638`；corrected Equal对原Equal `+0.269992`。

同一协议内的固定checkpoint差是观察值，不是跨训练seed显著性。
