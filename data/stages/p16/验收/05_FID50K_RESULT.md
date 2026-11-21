# P16 FID-50K 结果

Gate FAIL 后未启动训练或 FID；**P16 新增 FID 次数为 0**。没有生成 A/B 的 50K PNG、noise bank、FID feature 或 FID 结果文件。此停止行为符合任务书，不是缺失的评价步骤。

| 模型 | 训练状态 | P50 FID-50K | 相对历史 s=0.5 |
|---|---|---:|---:|
| 原始 P11 EMA DeMe s=0.5 | 历史实测 | 5.4089827665 | 0 |
| A 普通继续微调 | gate FAIL，未训练 | 未测 | 未定义 |
| B TEG-MD 蒸馏 | gate FAIL，未训练 | 未测 | 未定义 |

历史基准来自 P11 `scale_s0p5_P50_confirm50000_seed20261024/result.json`，原始 FID 为 `5.408982766483007`，模型 SHA256 为 `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`。历史 evaluation JSON SHA256：`9f2bbee478380fbeee3ef4b8ebe38bba1767f3d18c40ba742ce337c97ff2af16`。

预注册的 P16 评价原计划为 P50 leading DDIM、50,000 张、batch 16、3,125 batches、每 batch seed `20261024 + batch_index`，FID reference SHA256 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`，pytorch-fid 0.3.0 / InceptionV3 pool3。该协议在本轮没有运行；没有 P16 noise hash 可与历史 bank 比较。

机器状态见 [`data/fid_results.json`](data/fid_results.json) 与 [`data/fid_comparison.csv`](data/fid_comparison.csv)。
