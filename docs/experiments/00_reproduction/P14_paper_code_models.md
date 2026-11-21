# 论文、代码与模型来源登记

## 原论文与方法身份

**Decouple-Then-Merge: Finetune Diffusion Models as Multi-Task Learning**，Qianli Ma、Xuefei Ning、Dongrui Liu、Li Niu、Linfeng Zhang，CVPR 2025。论文网页版本为 arXiv:2410.06664v2（2025-03-14）。官方项目页称其为 CVPR 2025 论文官方实现，并列出 CIFAR `google/ddpm-cifar10-32` 作为可用预训练模型。来源：[arXiv论文](https://arxiv.org/html/2410.06664v2)、[官方GitHub](https://github.com/MqLeet/DeMe)。

论文把不同 timestep 的去噪目标视作多任务，分成不重叠区间训练专家；Consistency Loss 约束 Student 与预训练 Teacher 的输出；Probabilistic Sampling 以 `1-p` 从该专家区间采样、以 `p` 从全区间采样；Channel-wise Projection 是 identity initialized 的 `C×C` channel mapping；merge 按 `theta_merged=theta+Σ w_i(theta_i-theta)`。论文 CIFAR 设置写四区间、每支 20K iteration、batch 64、LR `2e-4`、p=.4，并报告 Table 1 CIFAR Before-finetuning 4.42、DeMe after merge 3.51；其评估说明包括生成50K图片。详见论文 §§3、4、8、Table 1。不能将 Table 1 的4.42推断成我们当前本地固定权重与固定P50脚本所应得到的值。

## 官方仓库与实际执行代码层级

固定上游 commit：`13d74a81b73706ec1dfea8c0ad08f395acba24f3`，repo `MqLeet/DeMe`。工作区有 P05/P06 的 `source/original` 与 `source/patched`，还有实际生成 Full checkpoint 的 `DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py`。不能把 Full run 简称“运行官方原版”：实际入口是项目 overlay；其训练目标和 DeMe 核心流程来自官方，但全参数运行、CIFAR适配、严格权重校验、停止/恢复等有本地改动。

关键文件登记在 `data/source_code_registry.csv`、`code/`。固定源码哈希及正式命令在 P10/P12/P13 `source_sha256.txt`、`command.txt`。上游 repo 公开说明其使用 Hugging Face 预训练模型、训练/merge/inference入口和依赖；我们的 CIFAR训练和本地评估脚本是修改/补充实现。P7差异审计原文副本位于 `evidence/historical_reports/DEME_FID_ROOT_CAUSE_20261106/验收/01_官方与本地真实代码差异.md`。

## 基座和数据

| ID | 来源和身份 | 参数/文件身份 | 证据与限制 |
|---|---|---|---|
| Google non-EMA | Hugging Face `google/ddpm-cifar10-32` revision `267b167dc01f0e4e61923ea244e8b988f84deb80`。snapshot 路径见模型 registry。 | `.bin` SHA256 `ac3416a548879738893e935b42cab9119f51745b62bec4b6d8375e4d86e98ea4`；`.safetensors` SHA256 `1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f`；328 tensors。历史逐张量比较一致，文件哈希因序列化格式不同。 | `model_manifest.json`；训练代码从锁定 snapshot 严格加载。Hub model card标注 Apache-2.0。 |
| VainF EMA source | `VainF/Diff-Pruning` v0.0.1 发布的 CIFAR EMA export。 | source archive SHA256 `f46825d6b9f9801ab9515846bb2fd12e57025656184ca37afae35dba328c21c3`；source weight SHA `6a445c5ba3c6e6cf20a002be351cd813f6b81a1313cd77dfab03650439ee69f3`。 | Source manifest及P8/P9记录；其EMA身份按发布来源与转换证据识别。现实发布者身份不从账号名推断。 |
| VainF EMA converted | attention key 名映射后供固定本地 Diffusers strict load。 | converted base SHA256 `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`；328 tensors；reload tensor exact；key mapping `to_q→query`,`to_k→key`,`to_v→value`,`to_out.0→proj_attn`。 | `p10_base_manifest.json` 记录 strict load、数值一致和未改原始资产。 |
| CIFAR train | `uoft-cs/cifar10` revision `0b2714987fa478483af9968de7c934580d0bb9a2`，train parquet SHA256 `8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883`。 | ImageFolder 50,000 RGB 32×32，十类各 5,000。 | dataset manifest 记 license 为 unknown；不要在课程材料中声称已解决许可。 |

**基座混杂：**两套固定权重没有被证明来自同一训练 step 的 EMA/non-EMA 成对导出。A/B 结果是两个公开来源 checkpoint 的对照，不是 EMA 平滑的因果效应实验。没有第三个基座正式进入 P10 主矩阵。

## Projection / 参数量来源

CIFAR U-Net 配置的实际结构为四 down/four up block、通道 `[128,256,256,256]`。固定 patched `unet_2d.py::add_adapters` 在 down/up 非 `skip_conv` block 后和 mid 输出插入 identity `1×1 Conv2d(C,C,bias=False)`，得到 9 层；总 491,520 权重参数。原始 U-Net 35,746,307，Full Student 36,237,827。论文表格报告约36.80M；公开的其他默认13层六阶段配置含512通道，不能直接移植到 CIFAR。本地没有可信公开证据确定论文 CIFAR逐层插入配置，故保留9层并标注为 CIFAR-adapted implementation，不为凑参数量补层。逐层表见 `04_FULL_DEME_TECHNICAL_IMPLEMENTATION.md`。

## 权重和数据资产归档方式

`model_checkpoint_registry.json` 给出可核实的路径、SHA、类型和状态文件。完整权重与图片未复制到本归档 ZIP。已知重要身份包括原始两个 base、P10四支、P10 EMA四支、P12 Pooled、P13四支，以及被实际评估的 merge模型。缺少 SHA 的记录保留 null，不从目录名猜测文件哈希。FID reference 文件 SHA256 为 `c19ce14b10de729f5e9a0188673a80d140dab73f646b1f8ca0acaf4b64fe6043`。
