# 源码锁定与 P0.6 补丁审阅

## 源码来源

固定 DeMe commit 为 `13d74a81b73706ec1dfea8c0ad08f395acba24f3`。源码快照来自 P0.5 已验收的只读 `source/original/`，commit 元数据和 405 个原文件哈希随本交付保存。原始源码没有被修改。

从该快照建立独立 P06 工作树，应用 P0.5 `patches/DeMe_P05.patch`，再应用本轮 `patches/DeMe_P06.patch`。在临时副本重放两份 patch，并逐文件比对，407 个 patched tree 文件与交付 `source/patched/` 一致，0 个缺失、额外或内容差异；日志 `logs/source_and_patch_replay.log`。仓库 Git checkout 状态沿用 P0.5：固定快照已哈希验证，但完整 `.git` clone 未取得。

## P0.6 Smoke 控制

源码检查发现训练循环每个 epoch 都会进入预览生成逻辑；`save_images_epochs` 默认值为 1，主进程会分别对 teacher 与 student 生成图像。为避免最小 smoke 的 epoch 开始采样开销，P06 独立补丁增加 opt-in 参数 `--smoke_test`，并仅在此模式跳过预览生成。

此开关不改变默认正常训练，不跳过训练损失/consistency loss，不更改 gradient accumulation 或 optimizer update 计数，也不跳过独立的模型导出分支。最大 update 的退出逻辑仍由 P0.5 `OptimizerStepLimit` 控制，不依赖 epoch 结束。源码级结构检查 3/3 通过；真实 DeMe 训练、参数梯度、采样、更新次数和存档行为仍未验证。

## 补丁与验证范围

- `patches/DeMe_P05.patch`：继承 P0.5 源码契约修复。
- `patches/DeMe_P06.patch`：只改训练入口参数声明及 epoch 预览采样条件。
- `tests/test_smoke_test_flag.py`：标准库 AST 静态回归检查；不导入模型依赖。
- `tests/test_contracts.py`：P0.5 CPU 合同测试源码，本轮因环境阻断未运行。

`logs/source_compile_check.log` 仅验证 Python 语法；`logs/p06_patch_dry_run.log`、`logs/p06_patch_apply.log` 和 `logs/p06_patch_compare.log` 记录新补丁应用证据。没有升级依赖、删除 DeMe 核心机制或重构训练框架。
