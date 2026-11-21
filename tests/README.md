# 工作区完整性检查

在本机 Windows Python 环境执行：

python -X utf8 tools/check_integrity.py

该脚本检查原件与精选副本的 SHA256、关键文件、结果摘要主锚点，输出 audit/INTEGRITY_REPORT.json。

历史副本整理脚本：tools/organize_workspace.py，仅用于可追溯复制，不移动验收原始文件，遇到与之前复制内容不一致的本地文件会拒绝覆盖。

以上属于工程与证据完整性验证，不代表新的模型训练或 FID 评估。