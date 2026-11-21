# 02｜P11/P17 固定评价路径审计

**状态：PASS。** 本报告仅用同一 P11 checkpoint 做前向与 2 个固定噪声 batch 探针，不计算 FID，不覆盖历史结果。

## Loader 与 epsilon 前向

- P11 原始 loader：`/raid/huanghonglin/workspace/Generative/deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/scripts/run_p11_sampling.py`。P17 wrapper：`/raid/huanghonglin/workspace/Generative/deliverables/DEME_POSTMERGE_KD_AB_P17_20261118/scripts/run_p17_fid50k.py`。两者均加载同一个 P11 checkpoint `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`。
- 固定输入时间步：`[0, 25, 125, 249, 250, 499, 500, 749, 750, 999]`；输入 seed `2026111903`。输入相同：`True`；输出 shape 相同：`True`；均为有限值：`True`。
- 最大绝对 ε 差：`0`；RMSE：`0`；逐元素相同：`True`。

## DDIM 采样器、噪声 bank 与图像

- 两条入口 scheduler config 相同：`True`；50 个 leading DDIM timestep 列表相同：`True`；终端 alpha 相同：`True`。
- P50 使用 epsilon prediction、clip_sample=True、eta=0.0，terminal_alpha_cumprod=1.0。
- P11、P17 A/B 历史结果均记录 scheduler SHA `da5d9d26605d2aab854e8f2f2b26d3a407618de17b948bdb7d3846fb0561c7d3`，reference SHA `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`；每个 FID 使用 3,125 个 noise hash，P17 A/B 与 P11 全部相同。
- 重新生成但不落盘的两个 batch（每入口 32 张）与历史 P11 PNG 逐像素相同：P11=True，P17 wrapper=True；两入口生成图逐像素相同：`True`。固定噪声 hash 与历史 bank 匹配：两入口均 `True`。
- P11 源码声明从 `/raid/huanghonglin/workspace/Generative/deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/scheduler/scheduler_config.json` 读取 scheduler，但该子路径不存在；在本机冻结 Diffusers 环境下 P11 原始 loader 仍实际实例化成功且与 P17 根路径 loader 的配置、输出和图像完全一致。P11 官方结果 JSON 同样记录 base root scheduler SHA。观察到 locator 写法不同，没有发现有效评价路径差异。

## 判定

**未确认评价器/模型加载技术错误。** 对注册的模型、输入、scheduler、eta、50-step timetable 和前两批噪声，P11 与 P17 wrapper 完全复现。此探针排除了所测的 P50 loader/sampler 错配，不代表重跑或验证了所有历史 FID 运行环境；本轮没有重新运行 FID。
