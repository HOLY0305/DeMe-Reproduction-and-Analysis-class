# 源码分类与使用规则

src/train：P14 收录的 Full DeMe 运行源码及 shell。
src/actual_training_overlay：2026-10-28 实际训练入口的本地复制。
src/model：9 个 Channel-wise Projection 的 patched U-Net 源文件。
src/merge：Task Vector、模型合并及推理 wrapper。
src/evaluation：Raw、DDIM 及 corrected P100 参考采样入口。
src/methods/adapter_only：最初的 Projection-only 对照，不等同 Full DeMe。
src/methods/pooled、l2sp、minsnr_p15、p16_p17_mixed：各独立实验代码。

这些全部是实际来源文件的只读快照，不应混合拼接成虚构的“最终训练器”；报告中引用具体路径、版本和原命令。MA-BA 的完整在线训练源码、P11 正式 sampler、P18 诊断脚本及 P19 训练器尚待服务器补充。参阅 docs/04_REPRODUCTION_AND_CODE.md 和 tasks/LUNA_SERVER_SUPPLEMENT_TASKBOOK.md。

第三方官方源码在 vendor/deme_official_pinned；本地补丁位于 vendor/deme_local_patched。二者必须保持区分。源码实际 SHA256 和原文件路径见 audit/curated_file_registry.csv。
