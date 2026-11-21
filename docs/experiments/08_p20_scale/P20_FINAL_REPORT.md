# DeMe-P20 五点合并尺度最终报告

## 结果

本报告使用固定 P10 VainF EMA base 与同四支专家、P50 leading 50-step DDIM、seed 20261024。s=0 的历史 P8 translated EMA probe 与 P10 base 的 328 个张量逐位一致。s=0.25 使用原 P20 已生成样图，仅补做一次 FID。

| s | 每专家权重 | P50 FID-50K | 来源 |
|---:|---:|---:|---|
| 0 | 0.0000 | 7.0927834750 | historical P8 translated EMA probe; stage0 verifies bitwise identity with P10 VainF EMA base |
| 0.25 | 0.0625 | 5.7756970823 | P20 s=0.25 FID technical recovery |
| 0.5 | 0.1250 | 5.4089827665 | historical P11 P50 |
| 0.75 | 0.1875 | 5.6759614239 | P20 new P50-50K |
| 1 | 0.2500 | 6.6731304057 | historical P10 Equal P50 |

预设五点中观测到的最低 FID 为 s=0.5（FID=5.4089827665）。这只表示本固定网格上的最低观测值，不代表连续缩放系数全局最优。

s=0.25 相对 s=0.5 的 FID 差为 +0.3667143158；相对 s=1.0 的 FID 差为 -0.8974333234（负值表示 s=0.25 更低）。

## s=0.25 技术补全记录

原 P20 的首个 FID invocation 因 DataLoader 临时 Unix socket 路径过长，在首个特征 batch 前失败；原 `FAILED_NO_SCORE` 与异常日志保持原样。本次根据新的用户授权，使用完全相同的 P20 PNG、reference、P10/P11 FID helper、Inception pool3/2048D、FID batch 32 和 `num_workers=2`，仅将 Python multiprocessing 临时目录设置为 `/dev/shm/p20_tmp`，成功调用一次。没有重新生成图片。

现有 s=0.25 样图为 50,000 张可完整解码的 32×32 RGB PNG；3,125 个 batch artifact 与 marker 一致，3,125 个噪声哈希逐项匹配 P11 历史 bank。模型 SHA 与 P20 s=0.25 合并审计一致。

## 科研解释与限制

五点结果支持描述这套固定四专家 EMA Task Vector 合并在已测 P50 网格上的 FID 变化。该网格不支持连续尺度全局最优结论；s=0.5 曾基于 P50 历史结果选定，单训练 seed 也不能说明跨 seed 稳健性。P100 未新增。

补救新增 1 次 s=0.25 FID，原 P20 两个候选共尝试 2 次、其中 s=0.25 首次失败且 s=0.75 成功；加入本次补救后，得到 2 个有效新 FID 分数。训练更新=0，样图重生成=0，P100=0，P21 未启动。

原 P20 部分失败 ZIP继续保留于 `evidence/original_p20_partial_fail_stop.zip`，其 SHA256 sidecar 同目录保存；reference 的 SHA256 和路径记录在模型与补救审计中。所有补救与最终验收证据位于本独立文件夹。
