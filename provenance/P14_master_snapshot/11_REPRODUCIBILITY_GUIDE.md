# 历史运行入口与复现资料指南

本指南帮助 Work 阅读已有执行记录，不代表本轮重新运行或保证当前服务器状态仍然可执行。训练和FID本轮均未重跑。最准确的运行契约是原始分支 `command.txt`、`run_config.txt`、`source_sha256.txt`、状态与日志；归档副本保存在 `evidence/run_records/`，必要的自有脚本在 `code/`。

## 已记录环境

历史成功实验使用：

- Python `3.9.25`
- PyTorch `2.0.0+cu118`，CUDA runtime 11.8
- torchvision `0.15.1+cu118`
- Accelerate `0.33.0`
- Transformers `4.44.0`
- Datasets `2.20.0`
- NumPy `1.26.3`
- huggingface-hub `0.24.5`
- Diffusers `0.15.0.dev0`，从项目固定 patched source tree 导入，不是另装的新版包
- pytorch-fid `0.3.0`

当时环境 prefix 为 `/raid/huanghonglin/workspace/Generative/P06_20261020_01/env`；工作根目录为 `/raid/huanghonglin/workspace/Generative`。这是历史环境记录，并不意味着归档接收机器上已有该环境。版本证据在 `evidence/historical_reports/P06R_20261021/reports/ENV_HANDOFF_VALIDATION.md` 和 P06G版本日志。

## 数据和固定模型

- 数据：`uoft-cs/cifar10` 固定revision `0b2714987fa478483af9968de7c934580d0bb9a2`，train split转为 50K RGB 32×32 ImageFolder。真实数据manifest在 `evidence/run_records/DEME_REAL_EXPERIMENT_20261022/assets/cifar10/cifar10_imagefolder_train/dataset_manifest.json`。
- Google基座：`google/ddpm-cifar10-32` snapshot revision `267b167dc01f0e4e61923ea244e8b988f84deb80`。训练从本地snapshot离线加载，.bin和safetensors的tensor相同但序列化文件hash不同。
- VainF EMA：按公开Diff-Pruning v0.0.1导出权重，经48个attention key重命名后strict load 328/328 tensors；P10使用转换文件SHA `7adac83c...a7dd9`。
- Reference：CIFAR train 50K `pytorch-fid 0.3.0` 统计，SHA `c19ce14b...fe6043`。

模型文件和图片不在本归档包内；从原Linux位置获取，不要将non-EMA专家和EMA基座混合。

## 训练入口与可复核命令

下列均是实际成功执行记录的入口或命令证据，不是本轮执行命令：

### Adapter-only DeMe

正式分支真实命令副本：[`branch_00/command.txt`](evidence/run_records/DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/branch_00/command.txt)；其余B1–B3也位于相邻branch目录。训练器是本地patched DeMe `train_unconditional_deme.py`，原始调用包含 `--train_batch_size 64 --gradient_accumulation_steps 1 --learning_rate 0.0002 --lr_scheduler constant --lr_warmup_steps 0 --kd_global_ratio 0.4 --add_lora_layer --use_ema`；**这是一种adapter-only历史配置，不等于P10 Full DeMe**。原始完整参数和差异在command.txt及`04_FULL_DEME_TECHNICAL_IMPLEMENTATION.md`。

### Google non-EMA Full DeMe

实际正式启动器：`deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/run_full_finetune_baseline.sh`；归档副本 [`code/full_finetune_launch.sh`](code/full_finetune_launch.sh)。单支确切命令副本例如 [`P10 Google B0 command`](evidence/run_records/DEME_REPRO_ALIGNMENT_20261028/runs/formal_full_finetune_20261028/branch_00/command.txt)。配置：每支20K、batch16×4、seed20261028、Full U-Net+9 Projection、p=.4、FP32、cosine/500 warmup、AdamW与EMA。执行时按B0→B3依序启动，每1K更新checkpoint；断点以最新完整Accelerate checkpoint恢复。启动脚本会跳过已有完成分支。

### VainF EMA Full DeMe

正式入口在原目录 `deliverables/DEME_BASE_SENSITIVITY_20261108/scripts/run_ema_full_deme.sh`；branch command/status副本位于 [`P10 EMA run records`](evidence/run_records/DEME_BASE_SENSITIVITY_20261108/runs/ema_full_finetune_baseline/)。这四支各从同一转换EMA基座初始化、各20K、seed20261028。其checkpoint绝不能与Google non-EMA支混成一个Task Vector集合。

### Pooled和L2-SP历史控制

- Pooled 80K完整执行命令：[`pooled80k/command.txt`](evidence/run_records/DEME_EMA_POOLED_CONTROL_P12_20261110/runs/pooled80k/command.txt)，源码归档副本 [`code/pooled_train.py`](code/pooled_train.py)。它只训练一个共享Student，连续cosine 80K，不做merge。
- L2-SP正式命令：[`P13 B0 command`](evidence/run_records/DEME_L2SP_TRAINING_P13_20261111/runs/formal_l2sp_baseline/branch_00/command.txt)；源码归档副本 [`code/l2sp_train.py`](code/l2sp_train.py)。固定λ=1e-6，其他P10 EMA Full训练设置保持。

实际训练入口调用中有 `--smoke_test` 参数，但在已用trainer内该参数只跳过epoch预览图像，不会替代或缩短`--num_iters 20000`/`80000`训练。要认定更新完成，查status和日志，而不是根据参数名判断。

## Merge、生成和FID的已验证入口

- P10非EMA训练后merge/evaluation脚本：原路径 `DEME_REAL_EXPERIMENT_20261022/runs/formal_baseline_20261022/evaluate_and_merge.py`，归档为 [`code/base_merge_evaluate.py`](code/base_merge_evaluate.py)。读同基座、同key/shape的四个最终EMA专家；使用task vectors与固定系数合并；完整run result保留模型和公式误差。
- P50：固定leading DDIM 50步，评估脚本来源见P7/P10的result JSON和脚本hash。原始DDPM入口副本 [`code/raw_evaluate.py`](code/raw_evaluate.py)。生成50K RGB32×32 PNG，再用pytorch-fid0.3.0计算pool3 2048维FID。
- P100 legacy：公开endpoint时间表和历史更新逻辑由 [`code/public_ema_ddim100.py`](code/public_ema_ddim100.py)记录；保留9个prev timestep错位的legacy结果身份。
- P100 corrected：[`code/p100_corrected_sampler.py`](code/p100_corrected_sampler.py)保留同一100点列表、修正每步prev为实际下一点，且末步用final alpha。corrected和legacy数据禁止混表。
- FID reference、noise bank、seed和sha证据：每个JSON/sidecar在`data/all_experiments.csv`行的`result_json_path`与`noise_bank_verification`字段；配对需看逐batch哈希，不只看seed文本。

## 断点恢复、权重规则和数据可比性

P10/P12/P13 checkpoint按1,000 updates保存完整模型、optimizer、scheduler、RNG/采样器和EMA状态，恢复时使用最近完整checkpoint。评估使用final update对应的DeMe EMA shadow参数。合并公式对每个同起点的base/experts做差，再乘权重加回base。只允许同一个base产生的Task Vector互相合并。

可比性审查顺序：先锁定base SHA、训练checkpoint SHA、训练方法、update预算、merge coefficients；再锁定P50/P100协议、reference SHA、样本数、生成seed规则和逐batch noise hash。不同协议或不同sample count的FID不能混成一个因果对照。单模型Pooled的连续80K optimizer/scheduler轨迹与四个独立20K分支并不完全匹配。

## 一次性复现的必要条件与边界

需要原Linux工作区中的数据、基座、训练checkpoint和reference；需要旧Conda环境及patched source路径；需要获准的GPU；需要检查`source_sha256.txt`和run_config与命令是否仍匹配。归档只包含必要脚本副本和小型证据，不包含运行环境、权重、数据图片或FID图片。读者若要重跑，须另行按课程/组织规则准备可用资源；本轮没有再次验证现有机器状态，也没有制作新的命令。
