# DeMe 实际复现操作指南

## 1. 现有环境和资产在哪里

工作区：`/raid/huanghonglin/workspace/Generative`

已验证 Python 环境：`/raid/huanghonglin/workspace/Generative/P06_20261020_01/env`

固定patched source：`/raid/huanghonglin/workspace/Generative/deliverables/P06_20261020_01/source/patched`

真实数据：`/raid/huanghonglin/workspace/Generative/deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_train`

固定模型：`/raid/huanghonglin/workspace/Generative/deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167`

已授权训练GPU UUID：`GPU-a413347d-e341-ea31-7b08-2edac0221c5b`。该UUID来自之前明确授权；实际运行时仍应遵守共享服务器规则、固定UUID，不能自动换GPU。

关键验证版本：Python3.9.25、PyTorch2.0.0+cu118、torchvision0.15.1+cu118、Accelerate0.33.0、Transformers4.44.0、Datasets2.20.0、Diffusers0.15.0.dev0（patched source）。

## 2. 先理解已经存在的正式产物

本轮资料整理不启动训练。正式full-finetune输出已经在：

`deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/`

其中：

- `run_config.txt`：seed、batch、scheduler、timestep和更新数。
- `branch_00` 到 `branch_03/status.txt`：各支COMPLETE状态和最终checkpoint hash。
- `branch_XX/output/checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin`：各支EMA后模型。
- `evaluation/final_merge/`：Equal merged model。
- `evaluation/final_fid.json`：Equal FID9.640909。
- `evaluation/final_merge_refined/` 和 `final_fid_refined.json`：Search-selected模型/FID9.237117。
- P5额外Scale-matched与leave-one-out结果：`deliverables/DEME_REPRO_CLOSURE_20261104/merge_control_5k/`。

读状态/配置的无写入命令示例：

    cd /raid/huanghonglin/workspace/Generative
    cat deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/run_config.txt
    for b in 00 01 02 03; do cat deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_${b}/status.txt; done

不要重新执行已完成的run以“确认”结果；先看现有JSON和hash。

## 3. 正式训练入口和真实参数

正式脚本：[`run_full_finetune_baseline.sh`](../../DEME_REPRO_ALIGNMENT_20261028/scripts/run_full_finetune_baseline.sh)

实际已经执行过的B0命令逐字保存在 [branch_00/command.txt](../../DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_00/command.txt)；其他三支的文件名分别为branch_01到branch_03/command.txt。状态与Checkpoint不需要重跑即可核验。

它固定以下内容：

- `CUDA_VISIBLE_DEVICES`为授权GPU UUID；不扫描或自动挑别的卡。
- 离线读取固定源、模型、数据与reference。
- 每个分支开始前看该授权GPU可用显存；不足时等待，不杀其他用户进程。
- 对同一run目录核验源码、数据、模型和reference hash，避免混合不同版本。
- 每支20K有效updates，范围B0 `[0,250)`、B1 `[250,500)`、B2 `[500,750)`、B3 `[750,1000)`。
- batch16、accumulation4、有效batch64；FP32；LR2e-4；cosine/500 warmup；p=.4；EMA；完整U-Net与projection。
- 若分支已有latest checkpoint，resume；已完成分支跳过；四支全完成后才调用评估器。

如果要重现新的一套训练研究，应先复制为新的唯一run root，并记录独立seed；不应把新运行写回本次正式产物目录。当前任务没有要求新训练，故这里不执行启动命令。

脚本生成的实际训练器调用形如：

    /raid/huanghonglin/workspace/Generative/P06_20261020_01/env/bin/python \
      /raid/huanghonglin/workspace/Generative/deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py \
      --train_data_dir /raid/huanghonglin/workspace/Generative/deliverables/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_train \
      --model_config_name_or_path /raid/huanghonglin/workspace/Generative/deliverables/DEME_REAL_EXPERIMENT_20261022/assets/model/google-ddpm-cifar10-32-267b167 \
      --resolution 32 --num_iters 20000 --train_batch_size 16 \
      --gradient_accumulation_steps 4 --learning_rate 0.0002 \
      --lr_scheduler cosine --lr_warmup_steps 500 --seed 20261028 \
      --ddpm_num_steps 1000 --ddpm_beta_schedule linear --prediction_type epsilon \
      --kd_low 0 --kd_high 250 --kd_global_ratio 0.4 \
      --checkpointing_steps 1000 --checkpoints_total_limit 2 \
      --smoke_test --use_ema --add_lora_layer --full_unet_finetune \
      --logger none --dataloader_num_workers 0 --output_dir NEW_BRANCH_OUTPUT

对于B1/B2/B3只替换`--kd_low`、`--kd_high`和独立输出目录。正式脚本中的`--smoke_test`仅跳过训练中预览采样，不会把更新数改成Smoke步数。

上面是从已运行脚本还原的命令结构。它使用`NEW_BRANCH_OUTPUT`占位，不能原样执行覆盖历史目录；真实命令逐分支保存在正式run的各`branch_XX/command.txt`中。

## 4. Resume 与 Checkpoint

Full trainer每1000有效updates调用Accelerate保存训练状态，包括模型、optimizer、LR scheduler、EMA与随机状态；模型导出目录同时保存EMA权重。恢复时使用`--resume_from_checkpoint latest`。正式shell脚本会先检测该分支是否已经有checkpoint，然后再添加resume参数。

查看已有状态：

    cat deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_00/status.txt
    ls deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_00/output/checkpoint-20000/unet_ema_lora/

完整输出与SHA可在 [P4 Baseline记录](../../DEME_REPRO_CLOSURE_20261104/02_BASELINE_FINAL.md) 逐支核查。

## 5. Task Vector 合并和系数设置

基础函数：[`merge.py`](../../P06_20261020_01/source/patched/merge.py)，核心调用 `learn_addition(origin_path, finetuned_paths, output_dir, weights=...)`。

正式合并/评估入口：[`evaluate_and_merge.py`](../../DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py)。Full shell把`DEME_RUN_ROOT`指向Full运行目录后运行此脚本。它会：

1. 读四个`checkpoint-20000/unet_ema_lora/diffusion_pytorch_model.bin`。
2. 用固定模型加Projection作为共同起点。
3. 调用`TaskVector`差分与加权求和。
4. 保存 merged weights。
5. 校验模型/文件存在，生成5K candidate samples并算FID。
6. 依据5K候选记录继续细搜索。
7. 对选定候选用独立50K bank生成最终评估。

本地搜索具体候选空间由评估脚本实现；论文没有公开完整CIFAR权重网格。检视结果而非重跑：

    cat deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/evaluation/final_fid.json
    cat deliverables/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/evaluation/final_fid_refined.json
    cat deliverables/DEME_REPRO_CLOSURE_20261104/merge_control_5k/confirmation_50k/summary.json

## 6. 生成和 FID 实际配置

评估代码固定：scheduler从pinned Google model目录读取；50-step DDIM；batch16；50K final samples；每个batch以`sample_seed + batch_index`设generator；调用pipeline输出PIL；校验RGB及32×32后保存PNG。FID使用CIFAR train 50K reference，`pytorch-fid==0.3.0`，InceptionV3 pool3 2048D，FID batch32。

当前正式scale candidate的可复查入口和结果：

- [P5 5K候选记录](../../DEME_REPRO_CLOSURE_20261104/merge_control_5k/summary.json)
- [P5 5K paired bootstrap](../../DEME_REPRO_CLOSURE_20261104/merge_control_5k/paired_bootstrap_summary.json)
- [P5 50K确认结果](../../DEME_REPRO_CLOSURE_20261104/merge_control_5k/confirmation_50k/summary.json)
- [P5完整分析](../../DEME_REPRO_CLOSURE_20261104/merge_control_5k/RESULT_ANALYSIS.md)

## 7. 复现实验前应先看哪些差异

1. **不要把Adapter-only命令当Full DeMe。** Adapter-only的有效命令使用batch64×1、constant LR、无warmup、仅Projection trainable；Full run用batch16×4、cosine/500 warmup并更新整个U-Net。
2. **不要把13层默认Projection移植到CIFAR。** CIFAR配置的真实U-Net只有四个down/up block；本地固定patch按skip-conv规则得到9层。论文CIFAR逐层表仍未知。
3. **不要把FID点数当训练seed方差。** 同noise paired bootstrap条件于固定checkpoint，说明采样bank波动，不说明训练重复波动。
4. **不要覆盖历史结果。** 新训练应设全新run root、新seed并复制/调整正式脚本；历史source/data/model/reference hash须重新核对。
5. **不要用P5结论声称B0有害。** Scale-matched优于Equal、normalized B0-off较差，现有结果支持全局幅度控制，不支持特异删除。

