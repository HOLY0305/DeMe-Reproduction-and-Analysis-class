# P100 DDIM timestep / `prev_timestep` 一致性诊断

## 两个协议的身份

- `P100_legacy`：保留 P9 冻结的 Diffusers endpoint timetable 与旧 `scheduler.step()` 固定 stride 行为。100 个列表 timestep 由端点 linspace 整数化得到：`[999, 989, 979, 969, 959, 949, 938, …, 61, 50, 40, 30, 20, 10, 0]`。该协议用于继承 P9/P10 历史结果，未覆盖或修复。
- `P100_corrected`：使用完全相同的 100 个 timestep，eta=0、epsilon prediction、linear beta、clip_sample、beta/alpha 和其他 scheduler 配置不变；每一步显式以列表下一项为 `prev_timestep`，最后一步取 `final_alpha_cumprod`。改动只涉及 DDIM 前一时刻的索引。

完整列表和每次转换记录见各探索结果 JSON；corrected 采样实现是 [`../scripts/run_p11_sampling.py`](../scripts/run_p11_sampling.py) 中的 `corrected_ddim_step` / `corrected_p100_images`，P9 旧调用为 `public_sample`。P9 源文件 SHA256 为 `1d8b91e84f2b193f956140ce13241f4ef7bbdfb0b92dacb37f8acfaf0fc4eae7`；本轮脚本与数值 probe 哈希见 `../runs/sampler_probe.json` 和每个结果 JSON。

## 错位审计

固定 100-step 列表中 9 次旧 stride 计算与列表下一项相差 1：

| 序号 | `t` | legacy step 采用的 prev | 列表真正下一项 |
|---:|---:|---:|---:|
| 5 | 949 | 939 | 938 |
| 16 | 838 | 828 | 827 |
| 27 | 727 | 717 | 716 |
| 38 | 616 | 606 | 605 |
| 49 | 505 | 495 | 494 |
| 60 | 394 | 384 | 383 |
| 71 | 283 | 273 | 272 |
| 82 | 172 | 162 | 161 |
| 93 | 61 | 51 | 50 |

其余非终止转换匹配。终点 `t=0` 的旧 step 产生负 prev index，scheduler 按其 `final_alpha_cumprod` 分支处理；corrected 实现明确以同一终端 alpha 处理。corrected 的 100/100 转换审计 mismatch 为 0；它不改变 beta schedule、prediction type、clip 或 eta。

## 固定噪声数值 probe

使用同一 EMA Raw、seed `20261109` 的一组固定 16 张噪声和同一 100 步列表：旧局部循环逐像素等于 P9 `public_sample`。corrected 的 transition mismatch 为 0，所有输出有限。legacy 与 corrected 的最终 latent mean absolute difference 为 `0.0091663`，max 为 `0.2109111`；uint8 图像 mean absolute difference 为 `1.1674`、max 为 27，70.71% 像素通道值不同。更早的离散 step 差异会沿后续去噪累积，因此采样器修复足以改变生成图像，不能把 P100 legacy 与 corrected 当成相同评价协议。

scale=0 合并模型带 identity Projection，与原始 EMA U-Net 在相同输入及 t=[17,731] 的输出 max/mean absolute difference 均为 0，验证 Raw 对照没有因结构包裹改变模型函数。

## 同 bank FID 对照

本节的 4,992 张 bank 与 P100 legacy 同 bank，seed `20261109`，逐 batch noise hash 对齐。相同的 FID reference、pytorch-fid 0.3.0、RGB PNG 保存和模型 checkpoint 用于两种 sampler。探索结果完成后填入：

| 模型 | P100 legacy FID | P100 corrected FID | corrected − legacy |
|---|---:|---:|---:|
| EMA Raw | 9.205626 | 10.429155 | +1.223528 |
| EMA DeMe Equal | 9.696591 | 10.424215 | +0.727624 |
| EMA DeMe scale 0.75 | 9.143389 | 9.593414 | +0.450025 |

在同一 4,992 个噪声下，Raw/Equal 的相对差从 legacy 的 `Equal − Raw = +0.490964`（Equal 较差）变为 corrected 的 `−0.004939`（几乎并列，Equal 点估计略低）。绝对差变化为 `−0.495903`，接近但略低于预设 0.50 阈值；排序反转条款已触发 matched corrected P100 50K Raw/Equal 确认。探索差约 0.005 远不足以单独认定 DeMe 改善。

原始结果与耗时保存在 `../runs/evaluations/ema_raw_P100_corrected_explore4992_seed20261109/`、`scale_s1p0_P100_corrected_explore4992_seed20261109/` 和 `scale_s0p75_P100_corrected_explore4992_seed20261109/`。Raw/Equal 排序反转已经按预注册规则触发一对 matched 50K Raw/Equal；运行入口为 [`../scripts/run_p11_corrected_p100_50k.sh`](../scripts/run_p11_corrected_p100_50k.sh)，结果完成后在此填入。

### 50K matched 确认

历史 P100 legacy Raw/Equal 与本轮 corrected 评估复用 seed `20261024`、batch size 16 和相同 noise-bank 生成规则。Raw 50K 已完成，Equal 正在执行：

| 模型 | P100 legacy 50K | P100 corrected 50K | corrected − legacy |
|---|---:|---:|---:|
| EMA Raw | 4.393660 | 5.610439 | +1.216779 |
| EMA DeMe Equal | 4.731531 | 5.444441 | +0.712910 |

同一 seed/noise bank 下，legacy `Equal − Raw = +0.337871`，corrected `Equal − Raw = −0.165998`，相对差变化 `−0.503869`。即旧实现中 Equal 略差，修正后 Equal 的点估计低 0.166；这只是固定训练轨迹和固定 50K 噪声样本的结果，差值不代表跨训练种子不确定性。P100 修正确实改变了分支合并的相对效果，不能将旧 P100 的负收益结论延伸到数学一致的协议。

Raw/Equal 原始 JSON 分别在 `../runs/evaluations/ema_raw_P100_corrected_confirm50000_seed20261024/result.json` 和 `../runs/evaluations/scale_s1p0_P100_corrected_confirm50000_seed20261024/result.json`。噪声及历史银行核对见 [`../evidence/p100_corrected_50k_matched_summary.json`](../evidence/p100_corrected_50k_matched_summary.json)：Raw/Equal 两组各有 3,125 个 batch hash，全部一致；与 P9 legacy Raw 和 P10 legacy Equal 历史银行也 3,125/3,125 一致。Raw/Equal 生成各 `7,137.87s` / `7,311.83s`；FID 计算各 `327.50s` / `141.42s`。P11 scale=0 Raw base 是 P10 转换后的 EMA checkpoint（SHA `7adac83c…`），其 EMA 源权重 SHA 与 P9 相同；identity Projection 的固定输入函数等价性 probe 为精确相同。

## 采样器使用判断

P100 legacy 保留为 P9/P10 历史兼容协议，适合复述历史结果，但 9 个离散 prev 错位已证实，未来不宜再作为唯一的数学一致性方法评价协议。P11 的历史 P100 scale `.75` 50K 确认仍按 pre-registered 任务跑完；后续方法结论优先依据 corrected 结果，同时在报告中将两个协议分开，不混算 FID。
