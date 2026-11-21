# A/B 受控训练状态

## 执行状态

| 轨迹 | 预注册目标 | 计划更新 | 实际更新 | 状态 |
|---|---|---:|---:|---|
| A 普通继续微调 | `L_noise` | 2,000 | 0 | 未启动：gate FAIL |
| B 分段专家蒸馏 | `L_noise + 0.25 L_expertKD` | 2,000 | 0 | 未启动：gate FAIL |

实现预检也未运行；正式预检 optimizer updates 为 0。没有 A/B loss log、训练命令、checkpoint、输入事件哈希或训练耗时。对应机器状态见 [`data/train_summary.json`](data/train_summary.json) 和 [`data/paired_input_audit.json`](data/paired_input_audit.json)。

## 若 gate 通过时的固定配置登记

下列配置来自预注册参数，仅用于保留本轮协议记录；本轮未实际采用：两条轨迹各 2,000 optimizer updates，seed `20261118`，CIFAR-10 train，microbatch 16、累积 4、名义 batch 64，FP32，AdamW betas `(0.95,0.999)`、eps `1e-8`、weight decay `1e-6`，LR `2e-5`，cosine schedule、100 update warmup，1000-step linear DDPM epsilon prediction，无模型 EMA。A/B 同初始化且同 train image/timestep/noise 输入流；只评价 update 2000。

训练配置和未执行状态见 [`data/training_protocol.json`](data/training_protocol.json)。不生成或推断 loss、paired-input SHA、更新耗时和模型 hash。
