# GPU Smoke Test 报告

`GPU_SMOKE=BLOCKED`，本轮真实 optimizer updates 为 0。

未满足前置条件：Conda 环境和依赖导入未通过；当前进程没有 `/dev/nvidia*` 节点；`nvidia-smi` exit 9；具体空闲 V100 及其共享授权均未确认。按任务书停止 GPU 阶段，没有下载模型或数据，没有尝试加载权重，也没有启动训练。

| 指标 | 结果 |
|---|---|
| GPU 型号 | PCI 枚举可见多张 V100 SXM2 32GB；可供本任务使用的卡 `UNKNOWN` |
| optimizer updates | 0 |
| effective batch / accumulation | N/A，未运行 |
| trainable parameter count | UNKNOWN |
| Teacher / Student / consistency loss | UNKNOWN |
| checkpoint save / resume | 未运行 |
| CUDA allocated / reserved peak | `UNKNOWN` |
| seconds per update / total GPU time | `UNKNOWN` / 0 |
| 正常退出码 | N/A，无 smoke 进程 |
| 新下载资产 | 0 GB |

主机和设备证据见 `GPU_ACCESS_DIAGNOSIS.md` 及 `logs/gpu_access_preflight.log`。本报告没有用 CPU 时间或理论估算代替实测。
