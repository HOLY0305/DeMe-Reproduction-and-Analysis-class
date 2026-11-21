# P50 FID-50K 结果

| 模型 | FID | 图数 | batch | DDIM steps | noise hash 匹配/3125 | checkpoint SHA256 | FID 计算秒 |
|---|---|---|---|---|---|---|---|
| 历史 P11 s=0.5 | 5.408982766500 | 50000 | 16 | 50 | 3125/3125 (历史自身) | 49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2 | 历史记录 |
| A | 8.250585481489 | 50000 | 16 | 50 | 3125 | cfe4d1ee330fc090bf5f8fc655f0afcbb5b8b556e346443ebada51072b7ad2be | 68.32214952260256 |
| B | 8.099118476988 | 50000 | 16 | 50 | 3125 | c6446f6ba2b3e2d53bb3ddaf52cecdd6a8da3a9afc358afd91a5abdf3c9a76da | 70.09453090280294 |

A/B 都是唯一一次 50K 评价：50-step leading DDIM，eta=0，batch=16，seed `20261024 + batch_index`，FID reference SHA256=`c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`，pytorch-fid 0.3.0 InceptionV3 pool3/2048D。A/B 的 3,125 个初始噪声哈希分别与 P11 历史 bank 全部精确匹配。

原始 P11/P17 `result.json`、每批噪声 hash、run log、进度、wrapper 与 scheduler/config 来源见 `evidence/evaluation/` 和 `data/fid_protocol_registry.json`。50K PNG 未打包，Linux 生成目录及其评估记录中样本路径保留。
