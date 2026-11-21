# P10 基座与采样协议登记

## 研究对象与固定条件

本轮比较固定的 CIFAR-10 数据、DeMe trainer、四个 timestep 区间、有效 batch 64、每支 20,000 个 optimizer updates、LR 2e-4、AdamW、cosine/500 warmup、p=0.4、FP32、EMA 和 9 个 identity-initialized Channel-wise Projection。seed 规则沿用正式 Full DeMe：每支都用 `20261028`，DataLoader shuffle generator 明确设为该 seed，workers=0。

只有预训练基座不同。不得将两组分支 Task Vector 混合。

## 基座身份

| ID | 基座 | 来源与固定权重 | 结构/加载状态 | 对照中的作用 |
|---|---|---|---|---|
| A | Google `ddpm-cifar10-32` non-EMA | Hub revision `267b167dc01f0e4e61923ea244e8b988f84deb80`；历史 P7 loader 实际优先读 `diffusion_pytorch_model.safetensors`，SHA256 `1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f`（同 snapshot `.bin` 另存 hash `ac3416a548879738893e935b42cab9119f51745b62bec4b6d8375e4d86e98ea4`） | 35,746,307 U-Net 参数；沿用既有本地 snapshot | P50 Raw/DeMe 已有真实结果；不重训 |
| B | VainF `Diff-Pruning` v0.0.1 EMA export | release archive SHA256 `f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3`；源 EMA U-Net SHA256 `6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3` | 328 个 tensor 经 48 个 attention key 名转换后 strict-load；全部 tensor 值 reload exact。P10 本地 snapshot 权重 SHA256 `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`。9 层 projection 输出 identity probe max abs=0。 | 本轮唯一新增训练基座 |

EMA 本地 snapshot 位于 `deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/`。它是同一 EMA tensor 值的 key-name/文件格式适配，不改写旧 Hub 或 P8 权重。EMA 结构先从固定 Hub CIFAR 配置构建，再逐 tensor strict-load；不兼容时会失败，不会保留随机初始化 tensor。

两份原始导出没有证明为同一训练时点的 EMA/non-EMA 配对，因此 A/B 是两个来源基座的比较，不把差异归因于“EMA averaging 单独造成”。

## 固定采样协议

| ID | 定义 | 固定入口与行为 | 重要限制 |
|---|---|---|---|
| P50 | 本地既有 leading 50-step DDIM | P50 原始代码路径：`DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py` 中 `make_pipeline` / `generate_samples`；配置、图像转换和 FID 与历史实验保持一致 | 50 inference steps；Diffusers leading timetable `[980,960,...,0]` |
| P100 | P9 source-audited VainF endpoint-uniform 100-step Diffusers DDIM | 冻结脚本 `DEME_EMA_100STEP_REPRO_20261108/验收/scripts/run_public_ema_ddim100.py`；SHA256 `65dd25b865a0ae339d900e353903afa0c4447eaf8981a04d910136068b2aacc9`。P10 evaluator 必须复用此 schedule 和 loop，不能替换成普通 leading 100-step。 | rounded endpoint linspace 999→0；保留源码固定 stride `t−10` 的 9 处 prev-timestep 错位，不静默修复。 |

两套协议均用同一 CIFAR-10 train 50K FID reference：SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`；`pytorch-fid==0.3.0`、InceptionV3 pool3/2048D；保存 RGB 32×32 PNG。候选间按每个 batch 固定 seed `20261024 + batch_index` 配对初始噪声，batch=16，目标正好 50,000 张。

P50 scheduler 已在 pinned 环境中直接核对：Google Hub、P8 EMA bundle、P10 EMA flat snapshot 都得到同一 leading 50 timestep `[980,960,...,20,0]`；转成 DDIM 后 beta、alpha、epsilon prediction、clip range、final alpha 与 offset 的有效设置一致。文件元数据的 `_diffusers_version` 不同，但不改变这组运行配置。

P100 具体 100 个 timestep 和逐步 `prev_timestep` 已记录于 P9 `runs/public_ema_ddim100_paired_50k/result.json`，P9 smoke 也证明其 wrapper 与来源 pipeline 在首批固定噪声上逐像素一致。本轮保持 P9 的已知错位，避免将另一种数值规则混入“P100”。

## 结果矩阵及计划

| 基座 | P50 Raw | P50 DeMe Equal | P100 Raw | P100 DeMe Equal |
|---|---:|---:|---:|---:|
| A Google non-EMA | 13.363528（已有） | 9.640909（已有） | 10.081825（本轮） | 8.306068（本轮） |
| B VainF EMA | 7.092783（已有） | 6.673130（本轮） | 4.393660（已有） | 4.731531（本轮） |

主合并系数固定 `[0.25,0.25,0.25,0.25]`。只有 Equal 主矩阵完成且出现可解释的基座差异，才考虑预先指定的 Scale-0.75 `[0.1875,0.1875,0.1875,0.1875]`；本轮不做大网格搜索。

四格均已完成 50K 评估。EMA DeMe P50 与 P8 EMA Raw 的 3,125 个初始噪声哈希相同；EMA DeMe P100 与 P9 EMA Raw 相同；P100 两基座的 Raw/DeMe 对照也逐批完全匹配。non-EMA 历史 P50 的两个结果沿用相同 seed 规则，但未保存可逐项核对的旧噪声哈希。

## 训练入口与运行位置

- 已验证 trainer：`deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py`，沿用其源码 hash `33cb0ae2a5a0279bb2ed215621a3facc9d2b666b4a48fd58dc4aa63ed607faed`。
- 固定 DeMe patch：`deliverables/P06_20261020_01/source/patched`；Task Vector merge 使用该处 `merge.py` / `task_vectors.py`。
- P10 新 run root：`deliverables/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline`。
- 获准设备：GPU0 UUID `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。其他共享进程不终止，运行器每支开始前读取 free memory 并等待至少 4,000 MiB。
