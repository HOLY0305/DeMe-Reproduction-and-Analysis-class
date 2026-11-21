# 配对训练结果

| 组 | updates | 逻辑输入事件 | 最终 raw SHA | 最终 EMA SHA | FID |
|---|---:|---:|---|---|---:|
| A | 2000 | 8000 | `ee0f557997ee6c666e829109ead6b5e720c3563d04bf4f13bb4fef38327b9d31` | `cb66685d1ab7b0960ec13595857cc4ef8fcdae79d454b6c11a71b1330148d57a` | 6.952119866457963 |
| B | 2000 | 8000 | `586c396c20d7f8ff481f3c999ea78d60f49671b41c0ac46a7edaff7d50435acc` | `e5c166c112de75e400e719b06769f53b23db4403e568451a42022e51953d9db5` | 6.999024068164772 |

A/B 初始 state digest 相同：`e9813c5e8519de754b6a29156f65e4f5442b3afe854974908b425809ef74cca9`。两组各自的 8,000 个逐事件 SHA 完全等于冻结的 P17 输入流，聚合 SHA=`423f3cf9df733d0359273937b7ca11c9b78c740b846e23d7491cbed4f580c743`。A/B 的训练配置、seed、数据、timestep、epsilon、optimizer、LR、裁剪、EMA 一致，B 只有额外固定 λ=0.25 的四专家路由输出 KD。完整逐步 loss/梯度/clip/EMA 日志位于 `runs/training/A|B/update_log.jsonl`。

每组恰好 2,000 条已提交 optimizer update；训练总结与快照登记有完整检查记录。不得用中间状态或 raw 模型替代最终 EMA。
