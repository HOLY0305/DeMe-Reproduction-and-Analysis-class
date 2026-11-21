# A/B 正式训练与严格配对

| 组 | updates | 有效样本调用 | 秒 | input stream SHA256 | final checkpoint SHA256 | state digest | peak allocated MiB |
|---|---|---|---|---|---|---|---|
| A | 2000 | 128000 | 566.96 | 423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743 | cfe4d1ee330fc090bf5f8fc655f0afcbb5b8b556e346443ebada51072b7ad2be | 359b158f8b679778d387a6ae389bfcf58cd7ef8fbdbba25472e6188e306cae01 | 1494.7 |
| B | 2000 | 128000 | 1229.03 | 423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743 | c6446f6ba2b3e2d53bb3ddaf52cecdd6a8da3a9afc358afd91a5abdf3c9a76da | eba12450d5579ff9227cc87a5c1173115c4b58ca494f8581d27791ed956d3830 | 2127.7 |

A/B 初始 state digest 都为 `e9813c5e8519de754b6a29156f65e4f5442b3afe854974908b425809ef74cca9`。两组分别独立从 P11 checkpoint 起跑，优化器与 scheduler 重置；全 8,000 个 `input_event_sha256` 序列逐项完全一致，aggregate SHA256=`423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743`。B 的四 bin 教师训练样本总数为 `[31986, 31990, 32028, 31996]`。

A 主干/Projection 参数差异 L2：3.07273 / 0.369042；B：3.04402 / 0.364459。

逐 update 日志、命令、环境、checkpoint SHA 和事件日志见 `evidence/training/A/`、`evidence/training/B/`。唯一用于正式评价的是 step=2000 raw Student。

技术事件：首次预检完成加载、路由、梯度和 smoke 检查后，在写审计时因报告变量名错误失败；保留了该次 failure JSON/status。修复纯审计引用后重跑同一 Stage 0/1，PASS。正式 A/B 各一次完整训练，均无中断或恢复。
