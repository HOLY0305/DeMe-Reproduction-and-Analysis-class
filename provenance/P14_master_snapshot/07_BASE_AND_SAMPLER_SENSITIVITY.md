# 基座、合并强度与采样协议敏感性

## 基座对照

P10主矩阵固定了Google non-EMA checkpoint与VainF EMA export。两者的Raw质量和DeMe增益不同：Google non-EMA的P50 Equal从13.363528降至9.640909；VainF EMA P50 Equal从7.092783降至6.673130。EMA Equal在corrected P100也从Raw5.610439降至5.444441，但差值较小。P50 scale.5后EMA DeMe为5.408983，表明Equal结果不能概括所有merge强度。

这支持的是：“DeMe观测到的收益会随所用预训练checkpoint和评价协议变化”。它不支持“EMA averaging本身导致收益变弱”，因为源权重没有证明是严格EMA/non-EMA时间点配对，且每个基座只有一条DeMe训练轨迹。也不能推出更好的base必然不适合DeMe。

## 合并系数混杂的拆分

Full non-EMA最初筛到`[0,.25,.25,.25]`（总和.75）FID9.237117；Equal是`[.25]*4`（总和1）。这同时移除B0并减弱整体Task Vector，不能说明B0有负干扰。P5补充：

- Scale-matched `[.1875]*4` 总和.75：9.151351。
- B0-off normalized `[0,1/3,1/3,1/3]` 总和1：9.863944。
- Equal：9.640909。

这一固定集合更符合“整体缩放可能有效”，不支持B0特异删除优于Equal。P5的38个候选中最佳值也经过模型筛选；不能把candidate ranking当跨seed稳健规律。

P11 EMA预先比较s=0、.5、.75、1。P50 4,992探索选择s=.5，并在独立50K bank确认5.408983；Equal6.673130。P100 legacy探索选择s=.75并50K确认4.264826。corrected P100的scale.75只有4,992探索，不是正式确认。scale最优依赖已有专家、采样协议和所测网格，不称普适最优。

## P100 sampler修正

P100 legacy和corrected共享endpoint的100个timestep、beta schedule、epsilon prediction、eta=0与clip等设置。P11发现9次旧`prev_timestep`索引误差，corrected指定相邻schedule项，transition mismatch从9归零。Raw/Equal 50K：

| | Legacy | Corrected | corrected−legacy |
|---|---:|---:|---:|
| EMA Raw | 4.393660 | 5.610439 | +1.216779 |
| EMA DeMe Equal | 4.731531 | 5.444441 | +0.712910 |
| Equal−Raw | +0.337871 | −0.165998 | 排序变化 |

这证实旧索引行为影响生成和两个固定模型的相对排序。它不证明corrected绝对FID一定更好；P100 legacy数可留作历史复核，但未来不作为数学一致性唯一协议。P50与P100之间还改变了时间点，不用两列差值单独推断采样步数作用。

## 专家Task Vector和去噪误差诊断

P11在同一base下以`tau_i=theta_i-theta_base`比较EMA/non-EMA。全局相对base位移：各专家约7.07%–7.55%，平均Task Vector相对base约5.10%（EMA）、5.22%（non-EMA）。EMA全局pairwise cosine依次约B0–B1 .238、B0–B2 .240、B0–B3 .239、B1–B2 .342、B1–B3 .336、B2–B3 .616；均为正，无法推出“梯度冲突”。Task Vector是累计参数位移，不是同一步梯度。

held-out 512张CIFAR test图像（每区间128）在共享图像/噪声/t下比较原始、四专家、Equal、scale.5。分段噪声MSE的专家不总是在自己的区间最好，EMA merge MSE与Raw差异接近；MSE不是FID，不能解释scale.5 FID收益的唯一机制。原始每模型SE与相关细节见P11的`heldout_noise_prediction_mse.json`副本。

## 原始DDPM 13.36 vs论文4.42

已确认：固定Hub revision、`.bin`与`.safetensors`张量一致；小型同噪声DDIM pipeline输出核对通过；官方reference stats在同50K PNG上只改变约0.0031。论文Table 1标注Before-finetuning引用Ho et al.，而4.42对应的实际权重hash、精度、reference split、FID预处理、row-specific sampler仍未知。论文一般实验描述的50-step DDIM不能单独证明表中引用数值使用同一个执行协议。论文公布Ho DDPM的3.17也不等于DeMe表中4.42。现有证据不支持以“单一采样器错误”定根因，也不需要继续为了逼近数字而调参。
