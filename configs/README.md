# 配置来源与工程复现

这个工作区不伪造单一“万能训练配置”。不同研究阶段确有不同运行入口。

官方环境参考：vendor/deme_official_pinned/environment.yml。
本地 patched 环境参考：vendor/deme_local_patched/environment.yml。
实际 P10 Full DeMe 的环境、学习率、seed、EMA、timestep 定义：provenance/P14_master_snapshot/05_TRAINING_AND_SAMPLING_PROTOCOLS.md、code 下的 shell launcher、历史运行命令。
P15 Min-SNR 固定 gamma=5：src/methods/minsnr_p15/ 的真实 overlay。
P17 配置和预检：data/source_p16_p17_mixed/。
P19 resolved EMA config、实际源码和 P11 正式 P50 sampler：待 Luna 补充。

新实验需要在独立目录固定 JSON/命令/代码 SHA，不可覆盖旧实验配置。