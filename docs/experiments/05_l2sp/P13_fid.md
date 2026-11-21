# P13 L2-SP-DeMe FID-50K 对照

**状态：三项固定评估均完成。** 四支 EMA experts 与两个合并模型来自同一 P10 VainF EMA 基座；FID reference、样本数和对应协议均固定。

## 预先固定的新增评价

| 合并模型 | 协议 | 图片数 | 本轮结果 |
|---|---|---:|---:|
| L2-SP Equal `[0.25]*4` | P50 leading DDIM | 50,000 | **6.958768** |
| L2-SP scale 0.5 `[0.125]*4` | P50 leading DDIM | 50,000 | **5.840133** |
| L2-SP Equal `[0.25]*4` | P100 corrected DDIM | 50,000 | **5.714433** |

Equal/P50 正式结果：**FID `6.9587680169`**，50,000 张，P50，seed `20261024`，merge checkpoint SHA256 `2a39463235bb41589e6b3d931052e4ecd497a9ff8889c5f13ed2b2daf1f13400`，FID reference SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。生成 `8,499.69 s`，FID `314.52 s`，噪声 hash 3,125/3,125 完整记录。原始 JSON：[result.json](../runs/evaluations/l2sp_deme_equal_p50_50000_seed20261024/result.json)。

scale0.5/P50 正式结果：**FID `5.8401328424`**，50,000 张，模型 SHA256 `65048b607460ba6da59efe38c73c4924737b107816951340cd707a217befe88c`，生成 `7,902.85 s`、FID `381.92 s`，噪声 hash 3,125/3,125 完整。原始 JSON：[scale0p5 result.json](../runs/evaluations/l2sp_deme_scale_0p5_p50_50000_seed20261024/result.json)。

P50 差值（低 FID 较好）：L2-SP Equal 比 EMA Raw `7.092783` 低 `0.134015`，但比原 DeMe Equal `6.673130` 高 `0.285638`；L2-SP scale0.5 比 EMA Raw 低 `1.252650`、比原 DeMe Equal 低 `0.832997`，但仍比相同 scale 的原 DeMe `5.408983` 高 `0.431150`。因此固定 λ 的锚定训练未在 P50 超过同系数原方法或历史最强结果；scale0.5 只是优于本轮 L2-SP Equal。

P13 Equal/P50 与 scale0.5/P50 的全部 3,125 个初始噪声哈希，与 P10 EMA DeMe Equal、P11 DeMe scale0.5、P12 Pooled 的对应 batch **逐项完全一致**，无 mismatch；机器可读核验见 [noise_bank_comparison_p50.json](../runs/noise_bank_comparison_p50.json)。

Equal/P100 corrected 正式结果：**FID `5.7144326145`**，50,000 张，模型 SHA256 同 Equal/P50（`2a39463235bb41589e6b3d931052e4ecd497a9ff8889c5f13ed2b2daf1f13400`），生成 `7,609.84 s`、FID `291.02 s`；噪声 hash 3,125/3,125 完整。100 个 timestep 转移相邻一致，`adjacent_transition_mismatch_count=0`。原始 JSON：[corrected P100 result.json](../runs/evaluations/l2sp_deme_equal_p100_corrected_50000_seed20261024/result.json)。

P13 Equal/P100 corrected 的全部 3,125 个初始噪声哈希，与 P11 EMA Raw、P11 DeMe Equal（scale=1.0）和 P12 Pooled corrected P100 的对应 batch **逐项完全一致**，无 mismatch；机器可读核验见 [noise_bank_comparison_p100_corrected.json](../runs/noise_bank_comparison_p100_corrected.json)。

P100 差值（低 FID 较好）：P13 L2-SP Equal 比 EMA Raw `5.610439` 高 `0.103993`，比原 DeMe Equal `5.444441` 高 `0.269992`。因此 P100 corrected 下，P13 Equal 未改善 Raw，也未达到原 DeMe Equal。

统一使用既有 CIFAR-10 train FID reference、pytorch-fid 0.3.0、50K RGB 32×32 PNG 和固定生成规则。P100 使用 P11 corrected sampler，不混入 legacy P100 结果。

| 新评价 | 生成耗时 | FID 耗时 | PyTorch peak allocated / reserved |
|---|---:|---:|---:|
| Equal P50 | 8,499.69 s | 314.52 s | 694.65 / 1,194 MiB |
| scale0.5 P50 | 7,902.85 s | 381.92 s | 694.65 / 1,194 MiB |
| Equal P100 corrected | 7,609.84 s | 291.02 s | 694.65 / 1,194 MiB |

三项生成用时合计 `24,012.39 s`（约 6.67 h），FID 用时合计 `987.46 s`（约 16.46 min）。服务器共享 GPU 整卡 used/free 另记录在每项 result JSON；PyTorch peak 是本进程统计。

## 历史对照（复用）

| 方法 | P50 FID-50K | corrected P100 FID-50K |
|---|---:|---:|
| EMA Raw | 7.092783 | 5.610439 |
| 原 EMA DeMe Equal | 6.673130 | 5.444441 |
| 原 EMA DeMe scale 0.5 | **5.408983** | 尚无正式 50K |

全部三项均为正式 50K 结果，使用 reference SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`、`pytorch-fid 0.3.0` pool3/2048D。seed 为 `20261024 + batch_index`，batch size 16，共 3,125 个 batch。P50 采样脚本 hash `a314e540…d8d545`；P100 使用 P11 corrected sampler 同一代码 hash，端点列表下相邻更新全部正确。三个原始 JSON 包含模型/脚本/reference 哈希、timesteps、噪声 hash、显存与耗时。未做跨训练 seed 统计；同一噪声 bank 只控制生成噪声，不代表训练随机性不确定度。

训练阶段合并入口最初因辅助模块未导出 `DDPMPipeline` 停止；导入位置修正后成功。首次 Equal/P50 加载又发现 checkpoint 实际存为 `UNet2DModel` 对象；评估器现先取 `.state_dict()` 再严格加载。这两次失败均发生在生成样本之前，无样本/模型训练结果被改动；详见 [恢复记录](../runs/evaluation_recovery_notes.txt)。
