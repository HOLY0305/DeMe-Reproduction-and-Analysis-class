# 最终证据与数据索引（2026-11-26）

## 1. 本轮新增归档

E1/E3 补充实验资料归档于：
`evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/验收/`

公开仓库保留报告、候选登记、CSV/JSON、可公开脚本和成本图；本地原始压缩包、模型权重、完整采样缓存及运行日志不纳入远程仓库。P0–P20 历史实验记录保持原样。

公开副本中的服务器账号路径已将账号名统一替换为 `researcher`；路径结构和实验数值保留，本地原始记录未修改。

## 2. E1/E3结果

### E1
- Gram第一主方向解释更新能量：50.3782%。
- 平均 Task Vector 与第一主方向余弦相似度：0.99643677。
- 平均更新平方范数约99.29%投影在第一主方向。
- 四专家在第一主方向投影同号。
- 逐层矩阵谱没有明显单一方向集中。
- 结论：支持专家更新存在共同方向；不支持“有害过度累积”因果结论。

### E3
| 策略 | 候选数 | 逻辑探索图像数 | 最佳探索FID | 最佳权重 | FID-50K |
|---|---:|---:|---:|---|---:|
| 一维尺度 | 5 | 24,960 | 10.247107900 | [0.125,0.125,0.125,0.125] | 5.408982766 |
| 受限多维 | 17 | 84,864 | 10.084852286 | [0.125,0.25,0.125,0] | 5.270170124 |

- 一维赢家50K结果复用P20严格匹配记录；多维赢家50K由本轮GPU4新确认。
- 多维减一维 FID：-0.138812642。
- 单维获得多维相对 Equal 基线改善量约90.11%。
- 单维逻辑候选评价量为多维29.41%，减少70.59%。
- 探索统一 P50 leading DDIM、50步、4,992样本、seed 20261109、312批共同噪声 bank。
- 新增13组探索、64,896张图像；新增50K确认图像50,000张。
- 未训练、未使用GPU0。GPU4 UUID：GPU-3a7025c4-24ad-b208-05dc-1ce06408a8aa。

### s=0.75身份
P11与P20 checkpoint 文件SHA不同，但337个state tensors键、形状、dtype一致，逐元素bitwise相同，最大绝对差0。因此复用P11探索结果，不补跑。

### P5纠正
Google non-EMA Adapter-only系数控制/transfer搜索已执行；B0/B1训练因素2×2 factorial只有计划、未执行；三臂训练horizon是另一项实验。不得混写。Google Full DeMe历史scale-matched对照也与Adapter-only搜索分开引用。

## 3. 成本口径

可靠成本结论是候选数5 vs17、逻辑探索图像数24,960 vs84,864。运行时间有异常值：B0→B3约63,160秒，B2→B0约4,433秒；多维累计时间混合历史复用候选与本轮GPU4计时。不以运行时间宣称标准化加速倍数。原始数据见本轮归档的验收/data/results.csv、验收/data/search_cost_summary.csv。

## 4. 项目资产索引

| 主题 | 入口 |
|---|---|
| 项目概览 | README.md |
| 最终冻结叙事 | docs/01_research_narrative/FINAL_NARRATIVE_v1.0.md |
| 原始用户叙事草稿（历史） | docs/01_research_narrative/叙事逻辑_用户修订原稿.md |
| 证据链 | docs/02_EVIDENCE_CHAIN.md |
| P0–P20实验索引 | docs/03_EXPERIMENT_INDEX.md |
| 历史最终研究状态 | docs/08_FINAL_RESEARCH_STATUS.md |
| P20五点尺度报告 | docs/experiments/08_p20_scale/P20_FINAL_REPORT.md |
| P15 corrected P100/Min-SNR | data/source_p15/、docs/experiments/06_minsnr/ |
| P16/P17混合与KD | data/source_p16_p17_mixed/、docs/experiments/07_expert_kd/ |
| 训练、合并、评价代码 | src/ |
| 官方与patched代码 | vendor/ |
| 项目历史与模型来源 | provenance/P14_master_snapshot/ |
| 复现运行手册 | docs/reproducibility/V2/REPRO_RUNBOOK.md |
| E1/E3原始证据 | evidence/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124_ACCEPTANCE/ |

## 5. 数据使用规则

1. 不覆盖原始JSON、CSV、日志、checkpoint和失败记录。
2. 不合并不同base家族结果。
3. 不混合P50 leading、P100 legacy、P100 corrected。
4. FID-4992用于候选筛选；FID-50K用于赢家确认。
5. 训练方法比较须核对训练预算、checkpoint、合并系数和评价协议。
6. P19本地汇总仍注明 original JSON pending；正式引用前回到验收报告及服务器来源核验。
7. 完整模型权重、全量50K图片和CIFAR-10训练数据不在workspace；模型路径/哈希索引见 audit/V2_server_delta/MANIFEST/MODEL_PACK_INDEX.csv。