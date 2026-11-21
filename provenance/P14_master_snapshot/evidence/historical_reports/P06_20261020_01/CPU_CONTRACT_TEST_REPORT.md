# P0.6 CPU 运行级契约测试报告

## 结论

`CPU_CONTRACT_TEST=BLOCKED`。Conda 环境建立阶段因官方 channel 代理连接被拒、离线缓存无 Python 3.9 而停止；按任务书没有继续运行依赖训练环境的合同测试。

P0.5 的 `tests/test_contracts.py` 已随交付保存，但本轮没有重跑。因此它在 P0.6 的计数为 **0 PASS / 0 SKIP / 12 NOT RUN (BLOCKED)**；P0.5 的旧结果不继承为本轮通过。

## 五项运行测试

| 测试 | 本轮状态 | 原因 |
|---|---|---|
| T1 TaskVector 数值、严格键/形状/dtype、非浮点 buffer | BLOCKED | 未建立含 PyTorch 的兼容环境，测试未执行。 |
| T2 DeMe 结构下 Teacher/Student 梯度和 consistency 更新 | BLOCKED | 未建立运行环境，未执行模型 forward/backward/optimizer step。 |
| T3 模型、optimizer、scheduler、EMA、步数和随机状态恢复 | BLOCKED | 未执行 CPU 优化或 checkpoint round-trip。 |
| T4 Accelerator 累积、精确停止与跳过 step 计数 | BLOCKED | Accelerate 未安装；未执行 Accelerator 循环。 |
| T5 Adapter 前向、非默认通道配置及序列化 | BLOCKED | PyTorch 未安装；未执行 module 构造或 state_dict 检查。 |

因此 `CHECKPOINT_RESUME=BLOCKED`，`TEACHER_STUDENT_GRADIENT=BLOCKED`。测试原件为 `tests/test_contracts.py`；本轮没有生成伪造的运行日志。

## Smoke 开关回归测试（仅静态）

新测试 `tests/test_smoke_test_flag.py` 只用 Python 标准库 AST 检查参数、采样保护条件和 optimizer-stop 源码结构。它在系统 Python 3.14 下 **3 PASS**，日志为 `logs/smoke_flag_static_test_rerun.log`。第一次运行中测试本身的 AST 属性匹配写错，1 项失败；修正测试谓词后重跑 3 项通过，失败原始日志保存在 `logs/smoke_flag_static_test.log`。这不验证真实训练、采样或模型输出，也不计入 CPU 运行级合同通过数。

修改后训练入口的 `compile()` 语法检查 exit 0，见 `logs/source_compile_check.log`；这也不证明依赖可导入或训练可运行。
