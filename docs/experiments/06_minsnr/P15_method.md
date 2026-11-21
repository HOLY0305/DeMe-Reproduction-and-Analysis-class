# Min-SNR-5-DeMe：方法与实现

## 研究问题与方法身份

本实验检验：在 DeMe 已把 1,000 个噪声 timestep 拆成四个区间专家后，进一步对每个样本的 epsilon 预测损失使用 Min-SNR-5 加权，能否改善合并模型的 CIFAR-10 生成质量。

Min-SNR-γ 来自 Hang et al., *Efficient Diffusion Training via Min-SNR Weighting Strategy*, ICCV 2023, pp. 7441–7451。论文将 timestep 视作多任务训练中的任务，并按截断的 signal-to-noise ratio 平衡 timestep 损失；官方资料见 [ICCV 论文](https://openaccess.thecvf.com/content/ICCV2023/html/Hang_Efficient_Diffusion_Training_via_Min-SNR_Weighting_Strategy_ICCV_2023_paper.html) 与[作者代码仓库](https://github.com/TiankaiHang/Min-SNR-Diffusion-Training)。

本地实验是已有 Min-SNR 与 DeMe 的固定组合验证，不把二者组合宣称为全新算法。γ 在训练前固定为 5；本轮不搜索 γ。

## 实际使用的损失

模型预测目标为 epsilon。对训练时 1,000 步线性 beta 日程：

\[
\bar\alpha_t=\prod_{s=0}^{t}(1-\beta_s),\qquad
\operatorname{SNR}(t)=\frac{\bar\alpha_t}{1-\bar\alpha_t},
\]

\[
w(t)=\frac{\min(\operatorname{SNR}(t),5)}{\operatorname{SNR}(t)}
=\min\left(1,\frac{5}{\operatorname{SNR}(t)}\right).
\]

对 batch 中第 \(i\) 个样本，先对 RGB 与空间维度求平均：

\[
\ell_i=\operatorname{mean}_{c,h,w}(\epsilon_{\theta,i}-\epsilon_i)^2,
\qquad
L_{\text{noise}}=\operatorname{mean}_i[w(t_i)\ell_i].
\]

总损失为：

\[
L_{\text{total}}=L_{\text{noise}}+L_{\text{consistency}}.
\]

代码只对噪声预测 MSE 乘以逐样本 \(w(t_i)\)。Teacher consistency 按 P10 定义原样计算，不乘 Min-SNR 权重。梯度累积仍由原 Accelerator 逻辑处理，没有增加额外除数。

## 代码位置与实现变化

- 原始训练器：deliverables/DEME_REPRO_ALIGNMENT_20261028/scripts/train_unconditional_deme_full.py
- P15 独立 overlay：deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/scripts/train_minsnr_deme.py
- 训练入口：deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/scripts/run_minsnr5_deme.sh
- 固定公式核算：deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/scripts/verify_minsnr_formula.py
- 核算原始 JSON：deliverables/DEME_FINAL_SUPPLEMENT_P15_20261117/evidence/minsnr_formula_audit.json

overlay 保留 P10 的模型初始化、四个 timestep 区间、global/local 抽样、冻结 Teacher、Consistency Loss、9 层 identity-initialized Projection、全 U-Net 微调、AdamW、cosine/warmup、模型 EMA、Checkpoint 和恢复逻辑。算法改动仅位于 epsilon MSE 计算；另记录未加权 MSE 与权重统计，便于解释训练行为。每条 OPTIMIZER_UPDATE 的 noise loss 与权重统计是该 optimizer update 内各 microbatch 指标的平均值；Consistency Loss 字段按 P10 原有日志实现记录最后一个 microbatch 的值。

实际代码用 noise_scheduler.alphas_cumprod[timesteps] 取当前 batch 每张图对应的 alpha-bar，形状为 [batch]；MSE 在非 batch 维度先约简为 [batch]，再逐项乘权并平均。权重通过 min(1, gamma / SNR) 稳定实现，并检查有限、非负且不大于 1。

## 数值核对

独立核算脚本按 1,000 个 beta = linspace(1e-4, 0.02) 手算 alpha-bar，再与现有 Diffusers scheduler 比较。十个边界/分段 timestep（包括截断边界 `t=129` 与 `t=130`）的权重最大绝对误差为 float32 舍入量级。另用四个不同 timestep 的合成逐样本 MSE 验证“先逐样本求均值，再乘对应样本权重”的结果与独立手算一致。详见 evidence/minsnr_formula_audit.json。

同一线性日程中仅 `t=0…129` 满足 `SNR(t)>5`，因此权重小于 1；`t=130…999` 的权重为 1。四个专家都以 `p=0.4` 从全局 `[0,1000)` 抽样，所以全局抽样会让每支都可能取到 `[0,130)` 并被降权；另外 B0 的 `p=0.6` 局部抽样也覆盖这 130 个时间步。若按均匀分布计算，B1–B3 每批 timestep 抽样中约 `0.4×130/1000 = 5.2%` 落入降权区；B0 则约 `0.4×13% + 0.6×130/250 = 36.4%`。这些是由固定采样规则推出的期望比例，不是训练日志实测比例；每次具体权重仍按实际 `t_i` 计算，运行日志记录了权重统计。该事实用于解释作用范围，不预判最终 FID。

正式训练前的真实短程验证（≤20 个 optimizer updates）结果见 evidence/minsnr_preflight.json；通过前不会启动四支正式训练。

## 固定训练契约

- 基座：P10 VainF EMA，U-Net 权重 SHA256 7adac83c6f929ecd59d05fed1c597cc3e655d13962c336299f9e3342267a5dd9
- Student：Full DeMe，9 个 Projection，36,237,827 个可训练参数
- Teacher：同一 EMA 基座、冻结
- 分支：[0,250), [250,500), [500,750), [750,1000)
- 每支 20,000 optimizer updates；batch 16×4 梯度累积；seed 20261028
- AdamW、LR 2e-4、cosine、warmup 500、FP32、EMA
- Probabilistic global timestep ratio 0.4
- Min-SNR gamma 5，仅作用于 epsilon-prediction MSE
- 合并只比较 [0.25,0.25,0.25,0.25] 与 [0.125,0.125,0.125,0.125]

实际完成状态、每支命令与 checkpoint hash 见 03_MINSNR5_TRAINING_EVIDENCE.md 和 data/checkpoint_registry.json。
