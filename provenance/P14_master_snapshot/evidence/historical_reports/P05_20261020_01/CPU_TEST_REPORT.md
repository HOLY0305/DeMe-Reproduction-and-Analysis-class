# CPU 契约测试报告

## 结果

命令：`P05_20261020_01/cpu-env/bin/python -m unittest discover -s deliverables/P05_20261020_01/tests -v`。实际日志在 `logs/cpu_unittest.log`。

- 共 12 个测试：7 PASS、5 SKIP、0 FAIL，进程 exit 0。
- 7 个 PASS 覆盖 N=5 时累积 1 和 4 的步数模拟、epoch/optimizer update 换算、恢复计数、checkpoint 名严格解析、训练循环静态保护、mid-feature 对齐静态保护。
- 5 个 SKIP 均因隔离环境未安装 PyTorch，涵盖 task-vector 数值与 key/shape/dtype 失败路径、teacher 无梯度且 student 获得梯度、EMA checkpoint round-trip、动态 adapters 的 forward/identity/state load-save。它们是 BLOCKED，不计作通过。
- patched 训练入口、merge、task_vectors、deme_contracts、自定义 U-Net 的 Python 语法编译日志在 `logs/py_compile.log`，exit 0。此项只验证语法，不证明依赖可导入或训练成功。
- 补丁在临时副本实际应用并逐文件比对成功，见 `logs/patch_apply_verify.log`。

## 测试范围限制

当前系统 Python 为 3.14.6，Python 3.9 不在 PATH；隔离 CPU 环境也只有 Python 3.14.6。torch 与 accelerate 均未安装。尝试建 Python 3.9 conda 环境时 Conda terms 网络请求遇到代理 PermissionError；直接 PyPI/PyTorch index 下载也不可用。没有把“系统 Python 不含 torch”误当成所有环境都不可用，而是创建了不复用其他项目的 isolated CPU venv，并用标准库执行可运行测试。依赖安装失败的细节没有被伪造成通过，完整环境状态见 `logs/host_preflight.log`。

**CPU_CONTRACT_TEST=PARTIAL: 7 PASS / 5 BLOCKED。** S1/S2 通过的是 helper 和逻辑模拟，不是带 Accelerate 的训练集成；S3–S7 的运行级验收仍未完成。
