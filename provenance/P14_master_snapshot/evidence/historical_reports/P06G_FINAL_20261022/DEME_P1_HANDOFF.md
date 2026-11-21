# DeMe P1 主线交接

## 已有证据

- 固定 DeMe commit：`13d74a81b73706ec1dfea8c0ad08f395acba24f3`。P0.6 的 patched source 与原始修复未在本阶段改动。
- Conda：`/raid/huanghonglin/workspace/Generative/P06_20261020_01/env`，Python 3.9.25、PyTorch 2.0.0+cu118/runtime 11.8、torchvision 0.15.1+cu118、Accelerate 0.33.0、Transformers 4.44.0、Datasets 2.20.0、NumPy 1.26.3；本轮实际导入版本成功。
- 自定义 Diffusers、UNet2DModel、EMAModel、TaskVector 与 OptimizerStepLimit 已由 P06R 通过导入验证。
- 本轮版本核验也确认 `diffusers 0.15.0.dev0` 从固定 patched tree 导入；初次未设置该源码路径时出现一次 `ModuleNotFoundError`，加上固定路径后的核验退出 0，见 `logs/env_readonly_versions*.log`。
- P06R CPU 契约测试 12/12；本轮再次运行 12/12。P06R 还验证 Accelerate checkpoint 恢复、小型 DeMe UNet teacher/student consistency 梯度、累积与停止规则。
- GPU 执行通道：B1 原生 SSH read-only Inventory PASS；本轮离线 Runner/Mock 回归 45/45。真实 CUDA Probe 仍 `PENDING_NATIVE_EXECUTION`，授权 UNKNOWN。

CPU 测试证明的是有限的运行级正确性，不代表 CUDA 数值正确、模型收敛或图像质量。

## 数据和模型资产检查

仅检查了 P06 工作区已知的数据/检查点/输出候选目录，以及用户缓存中的固定 Hugging Face/torch cache。逐路径证据在 `evidence/ASSET_PATH_CHECK.txt`：

- `/raid/huanghonglin/workspace/Generative/P06_20261020_01/data`、`checkpoints`、`outputs` 均不存在。
- 本地 Hugging Face hub 仅见 `models--PaddlePaddle--PP-DocLayoutV3` 的 refs/version 小文件，没有 `google/ddpm-cifar10-32` 权重快照。
- `/raid/huanghonglin/.cache/torch/hub/checkpoints` 不存在；已检查的 HF datasets/torchvision CIFAR 缓存路径未发现 CIFAR-10。
- 因此 CIFAR-10 数据与 DeMe 预训练权重均未在这些目标路径发现，资产版本/revision、文件哈希、许可和下载预算为 `UNKNOWN`。本轮未下载资产，也未做全盘搜索。
- 评测统计文件和正式 checkpoint 输出路径也尚未冻结；Smoke/Baseline 必须使用新的唯一输出目录。

## P1 下一步（计划，不是放行）

真正的科研执行顺序是：`DeMe P1：5-step GPU Smoke → Baseline 配置冻结 → 正式复现`。

### 进入 5-step Smoke 的必要输入

1. Supervisor 对 P06G-FINAL 交付包与 shell/helper/source SHA 独立审阅通过。
2. 管理员/资源所有者明确给出一张 V100 32GB 的完整 UUID、允许的共享方式和时间窗；执行前在原生 SSH 刷新显存/利用率。GPU probe 成功本身不授权训练。
3. 取得并锁定 CIFAR-10 来源/版本/划分及使用许可；取得 `google/ddpm-cifar10-32` 或课程最终指定的初始 checkpoint，记录 revision、下载来源、文件 SHA256 和许可。
4. 冻结 DeMe 5-step Smoke 参数与输出/Checkpoint 目录；保留完整原始 loss、teacher/student consistency、optimizer updates、环境和命令。
5. 单独批准 GPU 时间、显存预算和训练开销。当前实测训练 step time、峰值 allocated/reserved、显存、初始化与 checkpoint 时间均 `UNKNOWN`。

### 命令草案

以下仅用于后续主管审阅，包含尚未确定的资产与分支区间占位，**不可直接执行**。5 更新只验证完整 DeMe 训练链路；如使用 batch 1，这是工程 Smoke 设置，不是论文基线结果。不得去掉 DeMe 的概率时间步机制、teacher/student consistency 或 channel projection 来简化通过。

```bash
# DRAFT ONLY — resolve every bracket and obtain separate P1 approval first
CUDA_VISIBLE_DEVICES="<AUTHORIZED_GPU_UUID>" \
/raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/accelerate launch \
  /raid/huanghonglin/workspace/Generative/deliverables/P06_20261020_01/source/patched/train_unconditional_deme.py \
  --dataset_name "<LOCKED_CIFAR10_DATASET_ID>" \
  --model_config_name_or_path "<LOCKED_LOCAL_DDPM_CHECKPOINT>" \
  --resolution 32 --num_iters 5 --train_batch_size 1 \
  --gradient_accumulation_steps 1 --learning_rate 2e-4 \
  --kd_low "<BRANCH_LOW>" --kd_high "<BRANCH_HIGH>" --kd_global_ratio 0.4 \
  --checkpointing_steps 5 --smoke_test --use_ema \
  --output_dir "<NEW_UNIQUE_P1_SMOKE_OUTPUT_DIR>"
```

The exact branch range, whether the paper’s adapter/projection flags are enabled in this path, and any additional required arguments must be validated against the frozen training command before P1 approval. This draft makes no claim that it currently runs.

### Formal Baseline parameters and resource estimate

P0.5 `FAIR_EXPERIMENT_MATRIX.md` (included as `evidence/P05/FAIR_EXPERIMENT_MATRIX.md`) records the paper profile for CIFAR-10 as 32×32, four timestep branches, 20k iterations per branch, batch 64, learning rate `2e-4`, and global-sampling ratio `p=0.4`. It describes a single-seed baseline of 80k branch updates. The small code excerpts supporting CLI defaults, model loading, timestep sampling and checkpoint saving are in `evidence/DEME_P1_PARAMETER_SOURCE.md`; the repo README’s model IDs are in `evidence/DEME_README_MODEL_REFERENCES.md`. These are literature/source records, not measured results in this project; final config must freeze the precise branch boundaries, optimizer/scheduler, initialization, merge operator and successful optimizer update semantics. P0.6’s script defaults (batch 16, LR `1e-4`, resolution 64, 10k updates) are not the formal CIFAR-10 paper values and must not be silently treated as baseline.

No real DeMe GPU update has run. Total baseline wall-clock time remains `UNKNOWN`; do not extrapolate from CPU or the tiny CUDA Probe.

## 创新边界

P0.5/P0.6/P06G 的路径、哈希、退出码、Smoke 开关和恢复问题均属工程复现修复，不是科研创新。MA-BA 仍是 P0.5 审计中的待证伪研究假说；GPU 通道验证成功也不能证明其新颖性或收益。
