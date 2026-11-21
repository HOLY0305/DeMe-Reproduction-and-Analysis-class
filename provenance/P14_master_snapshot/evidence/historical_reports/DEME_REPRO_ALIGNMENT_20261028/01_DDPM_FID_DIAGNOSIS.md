# 原始 DDPM FID 差距诊断

## 结论

本地原始 `google/ddpm-cifar10-32` 的 FID-50K 为 **13.363528**，论文表中的未微调 DDPM 为 **4.42**，相差 **8.943528**。本轮没有发现本地 DDIM 推理代码相对官方 DeMe 推理路径的确定性实现错误。FID 差距的根因目前仍 **UNKNOWN**；现有证据不支持把它归因于 DeMe 训练或 MA-BA。

## 已核对的实现和实测

| 环节 | 实际核查 | 结果 |
|---|---|---|
| 权重 | 固定模型快照 `267b167dc01f0e4e61923ea244e8b988f84deb80`；`.bin` 与 `.safetensors` 逐张量完全相同（328 keys） | 未发现权重差异 |
| 采样器 | 1000 个训练步、linear beta `0.0001→0.02`、`clip_sample=true`、epsilon prediction；官方和本地路径均为 50-step `DDIMScheduler`、`eta=0`，测试步序为 980、960、…、20、0 | 配置和更新路径对齐 |
| 固定噪声比较 | 同一初始高斯噪声、同一精度下，对照 `DDIMPipeline.from_pretrained` 与本地 `DDPMPipeline + DDIMScheduler + DDIMPipeline` | FP32、FP16 各自的初始噪声、首步 U-Net 输出、首步 scheduler 输出及最终 uint8 图像哈希均一致 |
| 精度 | 正式 raw DDPM 记录使用 FP32；官方 DeMe 采样入口使用 FP16 | 单图 FP32/FP16 的最终像素最大差 1、平均差约 0.171；没有两种精度的 50K FID 对照，不能确认其 FID 影响 |
| 图像与 FID | 两边数值对照均走 pipeline 的 PIL 输出；本地 FID 使用 `pytorch-fid==0.3.0`、Inception pool3 2048 维 | 当前没有发现 uint8/PIL 路径错误；论文未公布足够的转换和 Inception 细节，无法证明完整协议相同 |
| 参考统计 | 本地使用固定 `uoft-cs/cifar10` train 50K；对已保存的同一批 50K PNG 改用仓库发布的 CIFAR stats 重算 | FID 从 13.363528 变为 13.366581，差 **+0.003054**；stats 选择不能解释大差距。仓库 NPZ 没有 split/preprocessing provenance，不能把它视为已证实的论文 reference |

论文报告 CIFAR-10 生成 50K 张图、DDPM 用 50-step DDIM，并给出原始 DDPM FID 4.42；论文没有公开 CIFAR reference split/stats、完整 FID 图像预处理，也没有足以重建每个采样细节的配置。[论文实验与实现细节](https://arxiv.org/html/2410.06664v2#S8) 官方代码固定版本见 [DeMe 仓库](https://github.com/MqLeet/DeMe/tree/13d74a81b73706ec1dfea8c0ad08f395acba24f3)。

## 如何解读 13.36

它是一个可重复的本地协议结果：固定预训练快照、50-step DDIM、50K CIFAR train reference、同一 PyTorch-FID 实现。已完成的官方 stats 重算没有改变结论；固定 latent 数值对照也没有找到 sampler 分歧。由于论文没公布 reference 与完整评估前处理，**13.36 与 4.42 尚不能视为严格同协议的模型质量比较**。本轮未重新生成 50K 图像，也没有为了接近 4.42 调 sampler 参数。

原始 DDPM 与论文的差异仍未定位。FP32/FP16 是一个尚未做 50K FID 对照的协议差异；它是待检验因素，不是已证实根因。
