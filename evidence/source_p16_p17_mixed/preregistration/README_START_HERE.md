# P17 上传与执行说明

本 ZIP 是发送给 Linux 服务器端 Luna Max 的完整实验包，**不是可直接运行的 trainer**。

**依次读取：**
1. `P17_TASKBOOK.md`：完整科研设计、权重 SHA、A/B 训练、损失、输入配对、评价、验收与停止条件。
2. `P17_PREREGISTRATION.json`：实验冻结参数。服务器解压后复制到新实验 `protocol/` 并记录 SHA256。
3. `P17_CHECKLIST.md`：执行与最终验收复核。
4. `P17_LUNA_COMMAND.txt`：可直接粘贴给 Luna 的启动指令。

**注意：** P16 Gate FAIL 保持原状。本轮 P17 不再做门控判断，且 B 使用全部四个 P10 原始 EMA 专家。新增正式训练仅 A/B 各 2K updates，新增正式 FID-50K 仅两次。

服务器项目根目录：`/raid/huanghonglin/workspace/Generative`。使用原路径解压本 ZIP 即可；不得修改 P10–P16 原始资产。
