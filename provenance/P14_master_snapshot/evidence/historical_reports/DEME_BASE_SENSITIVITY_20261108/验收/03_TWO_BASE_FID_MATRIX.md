# P10 两基座、两采样协议 FID 矩阵

固定 FID 条件：CIFAR-10 train 50K reference (`c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`)、`pytorch-fid==0.3.0`、InceptionV3 pool3/2048D、50,000 张 RGB 32×32 PNG。新运行 batch=16，batch seed=`20261024+i`，逐批记录初始 Gaussian SHA；同一 cell 中 Raw 与 DeMe 使用相同 scheduler/采样入口。

## 目标主矩阵

| 基座 | P50 Raw | P50 DeMe Equal | P100 Raw | P100 DeMe Equal |
|---|---:|---:|---:|---:|
| Google non-EMA | **13.363528** | **9.640909** | **10.081825** | **8.306068** |
| VainF EMA | **7.092783** | **6.673130** | **4.393660** | **4.731531** |

EMA DeMe Equal / P50 已完成：FID-50K **6.673130406**，相对 EMA Raw P50 改善 `-0.419653`（约 `-5.92%`）。新评估的 3,125 个初始噪声哈希与 P8 EMA Raw P50 完全相同（0/3,125 不匹配）。JSON 中 timestep metadata 在首次写出时误记为 scheduler 默认 1000-grid；实际 pipeline 调用明确使用 50 steps。原始 metadata 保存在 `result_pre_timetable_audit.json`，正式 `result.json` 已更正 timestep 列表，图像和 FID 未改变。

EMA DeMe Equal / P100 已完成：FID-50K **4.731530911**，相对同噪声 EMA Raw P100 `4.393660008` 差 `+0.337871`（约 `+7.69%`，质量变差）。3,125 个初始噪声哈希与 P9 EMA Raw P100 完全相同（0 不匹配）；P9 采样源脚本 SHA256 为 `65dd25b865a0ae339d900e353903afa0c4447eaf8981a04d910136068b2aacc9`，P10 评估器 SHA256 为 `6233cddaf34872880c3c05da543ba4394fe8ed7c18aa10c3d75cecaeb5921a3b`。P100 保留 9 处已知 prev-timestep 错位。现在完整矩阵显示 DeMe 在两个基座的 P100 结果不同：non-EMA 有改善，EMA 略变差；这只是单次基座/轨迹观察。

Google non-EMA Raw / P100 已完成：FID-50K **10.081824933**。50,000 张图使用固定 P9 入口、同一 FID reference 和 pytorch-fid 0.3.0；3,125 个噪声哈希与 P9 EMA Raw P100 及 P10 EMA DeMe P100 均完全一致。详见 `../runs/ema_full_finetune_baseline/evaluation/nonema_raw_p100/result.json`。

Google non-EMA DeMe Equal / P100 已完成：FID-50K **8.306068145**。它与 non-EMA Raw P100 的 3,125 个初始噪声哈希完全相同。固定 P100 下 DeMe 相对 Raw 改善 **1.775757 FID**（**−17.61%**）。

## 复用的真实 50K 结果

| 单元 | FID-50K | 原始 JSON/模型来源 | 复用依据 |
|---|---:|---|---|
| Google non-EMA / P50 Raw | 13.363528 | `DEME_EMA_PROTOCOL_STUDY_20261106/验收/evidence/P7/evidence/raw_ddpm_50k_result.json` | P7 真实样本与固定评估记录 |
| Google non-EMA / P50 DeMe Equal | 9.640909 | `DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/evaluation/final_fid.json` | `weights=[0.25]*4`；四支均20K |
| VainF EMA / P50 Raw | 7.092783 | `DEME_EMA_PROTOCOL_STUDY_20261106/验收/sampling_probe/ema50k.json` | P8 固定 EMA、P50 本地协议 |
| VainF EMA / P100 Raw | 4.393660 | `DEME_EMA_100STEP_REPRO_20261108/runs/public_ema_ddim100_paired_50k/result.json` | P9 公开 100-step 路径；与 P8 3,125 个 noise hashes 全匹配 |

## 本轮指定的新增单元

仅执行以下四个 50K 单元，不做系数搜索：

1. EMA DeMe Equal / P50：完成，见 `../runs/ema_full_finetune_baseline/evaluation/ema_deme_equal_p50/result.json`。
2. EMA DeMe Equal / P100：完成，见 `../runs/ema_full_finetune_baseline/evaluation/ema_deme_equal_p100/result.json`。
3. non-EMA Raw / P100：完成，见 `../runs/ema_full_finetune_baseline/evaluation/nonema_raw_p100/result.json`。
4. non-EMA DeMe Equal / P100：完成，见 `../runs/ema_full_finetune_baseline/evaluation/nonema_deme_equal_p100/result.json`。

评估脚本 `../scripts/evaluate_missing_cells.py` 只接受以上四个 task。P50 使用历史 leading timetable；P100 复用 P9 冻结的 `run_public_ema_ddim100.py` schedule/loop，保留9处 prev-timestep 错位，不换成普通 leading-100，也不修正。EMA Equal Task Vector 以 EMA base 为共同起点；non-EMA 对照复用历史 non-EMA 四支和 Equal 合并模型。不同基座 Task Vector 不会交叉合并。

每个新单元的 JSON、每批 noise hash、生成目录、模型 hash、采样代码 hash、reference hash、耗时和显存都保存在 `../runs/ema_full_finetune_baseline/evaluation/<task>/`。四个新单元均生成 50,000 张图，记录完整 3,125 批噪声哈希；P100 新 Raw/DeMe 对照及 EMA DeMe 与 P9 EMA Raw 的噪声哈希均为 0/3,125 不匹配。EMA DeMe P50 与 P8 EMA Raw 的哈希也为 0/3,125 不匹配。

## 完整矩阵的 DeMe 增益

`Delta = FID_DeMe - FID_Raw`；负值表示 DeMe 的 FID 较低。百分比以对应 Raw FID 为分母。

| 基座 | 协议 | Raw | DeMe Equal | Delta | 相对变化 |
|---|---|---:|---:|---:|---:|
| Google non-EMA | P50 | 13.363528 | 9.640909 | **−3.722618** | **−27.86%** |
| Google non-EMA | P100 | 10.081825 | 8.306068 | **−1.775757** | **−17.61%** |
| VainF EMA | P50 | 7.092783 | 6.673130 | **−0.419653** | **−5.92%** |
| VainF EMA | P100 | 4.393660 | 4.731531 | **+0.337871** | **+7.69%** |

P50 中 EMA DeMe 结果来自本轮新合并模型；P100 四个新/复用结果均使用同一个 P9 endpoint-Diffusers 调用、同一批初始噪声和同一 reference。P100 的 9 个 `prev_timestep` 错位在 Raw/DeMe 之间相同，故各协议内部的模型对照成立；P50 与 P100 的差异不能解释为只改变推理步数。P100 生成各约 7,126–7,405 秒，FID 特征与距离计算约 185–199 秒；P50 EMA DeMe 生成 7,561 秒、FID 166 秒。各次峰值显存约 695 MiB allocated / 1,194 MiB reserved（共享 GPU 显存总占用另见 JSON）。

P10 对每个基座仅有一条 DeMe 训练轨迹，FID 是单次固定 50K 样本的 point estimate；不把样本波动当作训练 seed 方差，也不把两个基座解释成严格配对的 EMA/non-EMA 训练状态。历史 non-EMA P50 结果遵循相同的生成 seed 规则，但旧结果没有逐批 noise hash，因此不声称字节级噪声匹配。P100 timetable 保留 9 处已知错位；跨协议差异还混有 sampler 实现行为。
