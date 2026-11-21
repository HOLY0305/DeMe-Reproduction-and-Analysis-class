# P16 资产身份与前向审计

## Student：P11 EMA DeMe s=0.5

- Checkpoint：`deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin`
- SHA256：`49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`
- P11 merge registry 权重：`[0.125, 0.125, 0.125, 0.125]`；四个来源 hash 与下列 P10 final EMA checkpoints 一致。
- 按 P11/P15 已用方式 `torch.load(..., map_location="cpu")` 加载完整 U-Net 对象，保留 9 个 Projection；未再次调用 `add_adapters()`。
- 共 36,237,827 个参数、337 个 state tensors。Student 的已加载 tensor state digest 与 P11 registry 的 `merged_state_sha256` 完全一致。
- 从同一 checkpoint 独立加载两份模型，以固定诊断输入执行 FP32 forward，输出逐元素一致，shape 为 `[4,3,32,32]`，输出有限；输出 SHA256 `30b3c71f80ffafd986033b0d05a6fc59565aeea39e7d7489b9ad17a55769697a`。

## 四支 P10 EMA Full DeMe Teacher

四支来自 P10 `ema_full_finetune_baseline/branch_00..03`，不是 P13/P15 专家。各自 `command.txt` 指定 VainF EMA base、`--use_ema`、完整 U-Net 微调、对应 timestep 区间和 20,000 updates；`status.txt` 标记 `COMPLETE updates=20000`，其中 checkpoint hash 与实际最终文件逐一相等。原始命令、状态和 source evidence 收录在 [`evidence/assets/`](evidence/assets/)；结构化登记见 [`data/asset_registry.json`](data/asset_registry.json)。

| Teacher | timestep 区间 | 最终 checkpoint SHA256 |
|---|---:|---|
| B0 | `[0,250)` | `80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5` |
| B1 | `[250,500)` | `ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d` |
| B2 | `[500,750)` | `5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e` |
| B3 | `[750,1000)` | `2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5` |

实际构造沿用 P10：从下列 VainF EMA base 创建 `DDPMPipeline` U-Net，确认 `adapter_list` 尚未插入后调用 `add_adapters()` 一次，再对每个 EMA checkpoint 做 `load_state_dict(..., strict=True)`。加载前逐 key 核对 337 个 Tensor 的 key、shape、dtype；四支均无 missing/unexpected keys，均为 36,237,827 参数、9 个 Projection，设置 `eval()` 且全部参数冻结。

- Base checkpoint：`deliverables/DEME_BASE_SENSITIVITY_20261108/assets/ema_converted_base/diffusion_pytorch_model.bin`
- Base SHA256：`7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`
- Base U-Net 参数：35,746,307；P10 manifest 核验 328 个 EMA Tensor strict-load、reload exact。
- Projection 实现：`deliverables/P06_20261020_01/source/patched/diffusers/models/unet_2d.py`，SHA256 `64eadf1134428e50e01e92ce8aeeed9e7de10af16b33081b5abdd8bbbfa80659`。
- P10 trainer：`deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py`，SHA256 `33cb0ae2a5a0279bb2ed215621a3facc9d2b666b4a48fd58dc4aa63ed607faed`。

四支 Teacher 均在授权 GPU 上对各自 bin 的固定输入执行 `no_grad` forward，显式读取 `.sample` epsilon 输出。输出均为 `[16,3,32,32]` 且有限；forward 前后 state digest 一致，Teacher 梯度均为 `None`。Student 的 512 张图像诊断和四支 Teacher 输出语义均符合 P10 的 epsilon 目标。

## 环境与设备

历史 pinned 环境为 `P06_20261020_01/env/bin/python`：Python 3.9.25、PyTorch 2.0.0+cu118、Diffusers 0.15.0.dev0（由 P06 patched 源码通过 `PYTHONPATH` 提供）、torchvision 0.15.1+cu118、pytorch-fid 0.3.0。只显示并使用授权设备 `GPU-a413347d-e341-ea31-7b08-2edac0221c5b`（Tesla V100-SXM2-32GB）。诊断前后显存空闲分别为 4,955 MiB 与 4,353 MiB；未触碰共享进程。
