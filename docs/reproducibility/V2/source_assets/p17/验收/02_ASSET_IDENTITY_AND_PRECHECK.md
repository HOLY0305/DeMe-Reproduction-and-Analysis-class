# 模型身份与训练前预检

## Student 与基座

- Student：`/raid/huanghonglin/workspace/Generative/deliverables/DEME_EMA_DIAGNOSIS_P11_20261109/runs/merge_models/ema_scale_0p5/diffusion_pytorch_model.bin`
- Student SHA256：`49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`
- P11 合并权重：`[0.125, 0.125, 0.125, 0.125]`
- P11 state digest：`e9813c5e8519de754b6a29156f65e4f5442b3afe854974908b425809ef74cca9`
- Student：36,237,827 参数、337 tensors、9 个 Projection
- P10 EMA base SHA256：`7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`

## 四支 P10 EMA 教师

| 专家 | timestep 半开区间 | checkpoint SHA256 | tensor 数 | 加载 |
|---|---|---|---|---|
| B0 | [0, 250] | 80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5 | 337 | strict=True |
| B1 | [250, 500] | ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d | 337 | strict=True |
| B2 | [500, 750] | 5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e | 337 | strict=True |
| B3 | [750, 1000] | 2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5 | 337 | strict=True |

四个 Teacher 均逐键/shape/dtype 精确核对后 `strict=True` 加载，337 tensors、9 Projections；所有教师 `eval()`、`requires_grad=False`，no-grad 前向后参数 digest 未变。

## Stage 0/1

- 状态：PASS；GPU：GPU-a413347d-e341-ea31-7b08-2edac0221c5b（Tesla V100-SXM2-32GB）
- 软件：Python 3.9.25 / PyTorch 2.0.0+cu118 / CUDA 11.8 / diffusers 0.15.0.dev0 / torchvision 0.15.1+cu118
- 预检开始/完成时显存空闲：4955 / 2015 MiB；B 最坏 16 样本全四 bin 峰值 allocated/reserved：1795.1/2028.0 MiB
- A/B 初始 state digest 相同：True；相同输入 forward 逐元素相同：True
- timestep `[0,249,250,499,500,749,750,999]` 路由：`[0, 0, 1, 1, 2, 2, 3, 3]`
- λ=0 gradient 等价：True；337 tensors 最大绝对差 `1.49e-08`
- 三步 smoke：A/B 主干和 Projection 均有实际参数更新（每类 tensor 数见 preflight JSON）。

完整模型注册表和 Stage 0/1 记录见 `data/asset_registry.json`、`data/preflight_audit.json`。
