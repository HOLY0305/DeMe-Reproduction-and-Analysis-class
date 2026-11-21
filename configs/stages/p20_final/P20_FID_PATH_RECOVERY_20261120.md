# P20 FID 临时路径故障与恢复记录（2026-11-20）

## 观察到的故障

s=0.25 的 50,000 张样图、3,125 个 batch marker、batch 记录及噪声哈希均已完整。唯一一次正式 FID 调用于 2026-11-20T07:20:13Z 写入 `STARTED`，随后历史 `pytorch-fid==0.3.0` helper 的 DataLoader worker 在首批（0/1,563）创建 multiprocessing resource-sharer socket 时触发 `OSError: AF_UNIX path too long`。超过 22 分钟没有任何 FID batch 进度，也没有数值或 `result.json`。

该 cell 的一次 FID 尝试已记为 `FAILED_NO_SCORE`，不重跑；保留全部样图与证据。错误发生于临时 Unix socket 路径，不是模型、采样器、FID 公式、reference 或样本输入。

## 对 s=0.75 的修复

将新 P20 进程的临时目录改为 `/dev/shm/p20_tmp`，并在调用历史 FID helper 前显式设置 `tempfile.tempdir`。这只缩短 DataLoader 临时 socket 路径，不改 FID helper、`num_workers=2`、预处理、batch size、reference、模型、噪声、采样结果或候选系数。随后继续预注册顺序中尚未尝试的 s=0.75，最多一次。

P20 总正式 FID 调用上限仍为 2：s=0.25 有 1 次失败尝试，s=0.75 有 1 次固定尝试。若 s=0.75 成功，最终交付仍标记为部分失败；因 s=0.25 无 FID 数值，不能给出完整五点曲线或五点网格最佳值。
