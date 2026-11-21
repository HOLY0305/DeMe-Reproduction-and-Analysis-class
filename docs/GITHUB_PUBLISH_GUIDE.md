# GitHub 发布指南｜DeMe 研究仓库

## 当前本地状态与范围
根目录为 `F:\CLASS\生成式\workspace`，这是经过 P0–P20 整理的科研项目。公开上传前应先确认第三方软件许可证；项目目前没有明确适用于全部代码的根许可证，`vendor/` 内含上游 DeMe 与 patched Diffusers 代码，**不要擅自统一声明 MIT 许可证**。

Git 版本控制应包含：`src/`、`configs/`、`docs/`、`data/` 下小型结果及 CSV/JSON、`assets/paired_samples/`、`provenance/`、`tests/` 和必要工具代码。通过 `.gitignore` 排除模型权重、三份大型 MA-BA `.npy`、FID reference `.npz`、训练 `.log`、ZIP 及部分本地交接资料。**排除文件仍留在本机，绝不删除。**

## 尚需用户完成的 GitHub 账户步骤
因为本机尚未登录 GitHub、没有 `gh`，也没有 `origin`，不能凭空替用户创建云端仓库。

最简单方式：
1. 登录 https://github.com/new。
2. Repository name 建议 `DeMe-Reproduction-and-Analysis`；Visibility 首次建议 **Private**，确认脱敏与上游许可后再决定公开。
3. 取消勾选自动生成 README、.gitignore 和 LICENSE（本地已有文件）。
4. 创建仓库，复制页面给出的 HTTPS URL，例如 `https://github.com/YOUR_ACCOUNT/DeMe-Reproduction-and-Analysis.git`。
5. 将真实仓库 URL 交给 ChatGPT（本机 Git 已安装，可由 ChatGPT 操作 Git 命令）；不要把密码、GitHub Token 或 SSH 私钥粘贴进聊天。

## 连接与推送（在 PowerShell）
```powershell
cd 'F:\CLASS\生成式\workspace'
git status
git config user.name "你的 GitHub 显示名"
git config user.email "你在 GitHub 设置的提交邮箱或 noreply 邮箱"
git commit -m "Initial research archive: DeMe P0-P20"
git remote add origin https://github.com/YOUR_ACCOUNT/DeMe-Reproduction-and-Analysis.git
git push -u origin main
```
其中 `git commit` 之前需要完成 `git add -A`；在本机准备阶段 ChatGPT 可以代为执行该动作。不要把示例 URL 原样复制去推送。

Windows Git 的首次 HTTPS 推送若未认证，会弹出凭据管理器或浏览器登录流程；由用户自己完成 GitHub 授权。不能向助手提供 GitHub 密码或 Access Token。GitHub 的仓库链接应以实际 `git remote -v` 和 `git ls-remote origin HEAD` 检查为准。

## 首次发布之后更新
```powershell
cd 'F:\CLASS\生成式\workspace'
git add -A
git commit -m "Update research artifacts"
git push
```
不需要每次重新初始化 Git 仓库，也不要反复上传 ZIP。

## 研究真实性与外部使用边界
- P20 五点 s=0/.25/.5/.75/1，P50 FID 为 7.092783/5.775697/5.408983/5.675961/6.673130，已测网格最优 s=.5。
- 完整 checkpoints、全部 50K PNG、CIFAR-10、部分 P0–P4 原始运行记录并未在仓库中；MA-BA seed20261032 只有部分跟进。
- 本仓库包含已核验的 112 张固定噪声配对样图，但 GitHub 仓库并不是可以零配置复训所有模型的完整 GPU 镜像。
- 若计划转为 Public：先审查 `vendor/` 的上游许可证/再分发许可、`audit/` 和 `docs/reproducibility/V2/` 的个人绝对路径与实验日志、引用及授权信息。没有第三方许可证时优先以官方 GitHub 源链接和 pinned commit 引用，而不是擅自将全部第三方源码公开再发布。
- 若后来发现某个 Token 曾被公开提交，需立即撤销该 Token 并处理 Git 历史；只在新 commit 中删除文件不能从旧历史中清除秘密。

本地项目审核记录：`audit/GITHUB_PREFLIGHT.json`（只记录潜在风险的规则名称和文件路径，不保存秘密值）。
