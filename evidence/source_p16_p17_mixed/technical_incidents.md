# P17 技术事件记录

1. 首次 Stage 0/1 检查完成模型身份、严格加载、边界路由、梯度、显存和两组各 3 步隔离 smoke 后，在汇总写入阶段因审计变量名错误触发 `NameError: asset_registry is not defined`。这次状态与错误 JSON 已保留在 `evidence/preflight/preflight_attempt_01_failure.json` 和 `preflight_attempt_01_status.txt`。尚未启动正式训练。修正报告变量引用后，按同一冻结配置重跑 Stage 0/1，结果 PASS。

2. 最终验收 ZIP 组装过程中，首次使用了错误的 taskbook 解压目录，修正后又补上 preregistration 读取变量。两次错误发生在证据打包脚本中，未触及训练 checkpoint、FID 样本、噪声 bank、P10–P16 文件或科学参数；最终 ZIP 由修正后的 assembler 重新生成并完成 SHA256/成员检查。

3. 正式 A/B 训练各一次、每组恰好 2,000 optimizer updates，无正式训练中断或恢复。P50 A/B 各执行一次完整 50K 评价，无因 FID 表现而重生成；3125/3125 噪声哈希均与历史 P11 bank 一致。
