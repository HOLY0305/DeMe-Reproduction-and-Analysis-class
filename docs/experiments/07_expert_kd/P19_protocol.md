# 资产身份与协议审计

## 模型身份

- P11 s=0.5 Student：SHA256 `49c48057fbb9437d71d292a601a70ae851e1be2a6afa7f9acf14e43b3d5ad2c2`；337 state tensors、9 Projection；完整 state digest `e9813c5e8519de754b6a29156f65e4f5442b3afe854974908b425809ef74cca9`。A/B 各自从同一文件初始化。
- P10 EMA base Teacher：SHA256 `7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9`；来自实际 P10 `DDPMPipeline.from_pretrained(model_config_name_or_path).unet`，冻结并 `eval()`。
- P10 四支 EMA 专家：B0 `80a563ec6f3d8cfb7746b87acbe7ddbc2562396af324dd7929d5213c32d4c0b5`，B1 `ab8671905adb797d91cae373296444367559a7ba69013fe52907d7e049ad635d`，B2 `5490ac591e1cae49cd56cd1675a78e193cb52c58424874521548db2aaca4716e`，B3 `2339d4e543470ef71143494ae528e13484cf1576744d9642d268f9aa6305d3b5`；按 P10 基座加九个 Projection 后 strict-load。

完整 tensor schema、实际文件路径/大小/SHA、Teacher 状态、P10 EMA 解析参数见 `runs/preflight/asset_identity.json`、`protocol/resolved_ema_config.json` 和 `code/source_manifest.json`。

## P10 EMA 真实配置

实际 P10 trainer 显式传入 `decay=0.9999`、`use_ema_warmup=True`、`inv_gamma=1.0`、`power=0.75`、`model_cls=UNet2DModel`、`model_config=model.config`；真实已执行命令启用 `--use_ema` 且没有 EMA override，CLI 默认值已核实。`min_decay=0.0` 与 `update_after_step=0` 来自 P10 实际导入 Diffusers 源码默认值。P10 在每个成功 optimizer update 后执行 `ema_model.step(model.parameters())`。完整源 SHA 和衰减语义已封存。

## 训练差异

P10 是时间区间专家训练，有 base Teacher consistency 与 EMA；P17 全时步 Student 从合并模型训练，未启用 EMA、未启用裁剪、LR `2e-5`，端点为 raw Student。P19 两组共同使用 P10 base consistency、P10 EMA、global-norm clip=1.0、LR `2e-6`；两组复用 P17 全局冻结输入流，2000 updates。A/B 仅差固定 `0.25 × routed expert KD`。P19 是匹配稳定条件下的 KD 增益检验，不识别 P17 单项退化原因。

逐字段数据见 `runs/preflight/protocol_diff.json`；此处数值依据已执行历史 config/command/trainer 审计。
