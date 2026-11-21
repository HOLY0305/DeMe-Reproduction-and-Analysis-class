# 本机 Work 交接说明

本资料包的接收者可以把这里当作项目事实、实验记录和代码入口的唯一第一站。P0–P13历史文件路径保留在各条记录里；需要核实某条事实时，优先看本包的原始JSON/command/status，再打开原始Linux资产。实验阶段已结束，本归档不要求本机Work启动任何新训练或采样。

## 快速阅读顺序

1. `00_MASTER_INDEX.md`：文件清单、计数、证据可信度和阅读顺序。
2. `01_PROJECT_OVERVIEW_AND_GOALS.md`：研究问题如何从复现发展到敏感性和控制实验。
3. `02_FULL_PROJECT_TIMELINE_P0_P13.md`：时间线、训练/FID/文档活动及原始出处；P0–P4缺失处保留UNKNOWN。
4. `03_PAPER_CODE_AND_MODEL_PROVENANCE.md`：原论文、官方仓库commit、两个模型基座、数据与Projection差异。
5. `04_FULL_DEME_TECHNICAL_IMPLEMENTATION.md`、`05_TRAINING_AND_SAMPLING_PROTOCOLS.md`：完整实现和评估协议。
6. `06_ALL_EXPERIMENTS_AND_RESULTS.md`、`07_BASE_AND_SAMPLER_SENSITIVITY.md`、`08_POOLED_AND_L2SP_STUDIES.md`：结果、科研现象和负结果。
7. `09_ENGINEERING_ISSUES_AND_FIXES.md`、`10_COMPUTE_COST_AND_ASSET_REGISTRY.md`、`11_REPRODUCIBILITY_GUIDE.md`：工程问题、资源和实际运行证据。
8. `12_FINAL_RESEARCH_FINDINGS_AND_LIMITATIONS.md`：可支持和不可支持的主张。

## 给课程论文/报告的材料索引

| 写作主题 | 事实材料 | 需要引用/核验的证据 |
|---|---|---|
| 引言与研究动机 | DeMe把扩散去噪timestep视为多任务并进行专家分解、再合并 | 原论文URL和第3节在`03`；课程文字不要把本地探索动机写成作者原始动机。 |
| Related Work | DDPM、DDIM、DeMe、task-vector/模型合并概念 | 原论文参考文献与固定官方repo；本包中的论文链接是首要来源。引用前再按课程格式核对正式出版信息。 |
| 方法 | 四段timestep、概率采样、Teacher consistency、projection、Task Vector | `04`对应真实代码与公式；`code/`有17+必要的本地训练/评估脚本副本，逐文件SHA见`data/source_code_registry.csv`。 |
| 复现实现差异 | Adapter-only与Full区分；9 projection；官方patch/overlay；FID reference | `03`、`04`、`09`。清楚写本地是CIFAR-adapted Full DeMe，不写成逐字运行原仓库。 |
| 训练设置 | 两基座四分支20K；Pooled80K；L2-SP固定λ | `05`、`08`，命令和分支status在`evidence/run_records/`。 |
| 主要结果表/图 | P50/P100协议分表；Raw/Equal/Scale/Pooled/L2-SP | 直接从`data/fid_master_matrix.csv`生成主表，从`fid_comparisons.csv`生成差值图；完整评估事件在`all_experiments.csv/json`。 |
| 基座敏感性 | Google non-EMA与VainF EMA固定权重对照 | `07`；声明权重不是同一训练时点的严格配对，不能因果归因EMA averaging。 |
| 采样协议敏感性 | P100 legacy九处错位和corrected相邻timestep | `05`和`07`；legacy、corrected绝不能放在同一P100列或直接解释成步数收益。 |
| MA-BA | 静态Skew微弱点差；在线四臂负向/不确定；utility成本 | `06`及原始MA-BA报告副本；bootstrap只估计固定模型的生成样本波动。 |
| Pooled对照 | 一条连续80K共享Student与四个独立20K专家 | `08`；强调optimizer moments/scheduler与epoch-tail差异，结论限于这一轨迹。 |
| L2-SP改进实验 | λ=1e-6真实进入训练、Task Vector压缩但FID更差 | `08`和`12`；把它作为负结果与既有正则化组合，不称原创成功算法。 |
| 局限与结论 | 论文FID协议/权重未知；seed数少；基座不是配对；Projection差异 | `03`、`07`、`12`；只使用“观察到”“本次固定checkpoint”等限定词。 |

## 适合制图的数据

- `data/fid_master_matrix.csv`：精简主矩阵；模型/协议尚未测得的格子为空。
- `data/fid_comparisons.csv`：同协议差值和解释限制，可画Raw→DeMe变化、Equal/scale或Pooled/L2-SP对照。
- `data/all_experiments.csv`：全部133条评估事件；列中有样本量与证据tier，可按正式50K/探索5K/方向探针筛选。
- `data/training_costs.csv`：主训练耗时、可取到的评价生成/FID时间、per-process显存与共享卡快照分列。
- `data/model_checkpoint_registry.json`与`source_code_registry.csv`：制作模型来源/代码流程图时用。

建议论文主表只展示同一协议、50K、明确训练身份的核心结果。5K/4,992用于探索和候选筛查，256张probe只用于方向观察；如图示这些值，应以样式或标注区分样本规模。

## 必须保持的解释规则

- FID越低越好；差值通常记作`FID_method − FID_control`，负值表示method得分更低。
- “EMA”有两层含义：VainF公开的**预训练EMA权重基座**，以及训练时Student维护的**模型EMA shadow**。它们不可混称。
- Teacher是冻结的原始基座副本；Student是正在微调的U-Net+Projection。Student EMA shadow是被保存和评估的滑动参数副本，不是Teacher。
- P50/P100是本项目协议标签；P100 legacy有prev-index错位，P100 corrected已修正。不要仅因都叫DDIM100就合并结果。
- 同seed不等于同初始noise。只有逐batch latent hash或明确sidecar匹配，才可以称配对生成bank。
- 生成图像bootstrap不估计训练seed方差。一条训练轨迹不能支撑普适方法结论。
- 论文4.42、3.51是论文表格中的外部结果，不是本地实测。

## 术语表

| 术语 | 本项目中的含义 |
|---|---|
| DDPM | Denoising Diffusion Probabilistic Model；训练时通过前向加噪并学习预测噪声，生成时逆向去噪。 |
| DDIM | 一类可选的确定性/非随机采样更新路径；本地FID所用步数和timestep表影响结果。 |
| FID | Frechet Inception Distance；比较生成图像与真实图像的Inception特征分布，数值越低越好。 |
| EMA | Exponential Moving Average。此处需注明是预训练VainF EMA checkpoint，还是训练Student参数的EMA shadow。 |
| non-EMA | Google Hub固定snapshot中的普通模型权重；不是已证明与VainF EMA同一step的配对模型。 |
| DeMe | Decouple-Then-Merge；将timestep范围拆成专家分别微调，再通过Task Vector合并为单个模型。 |
| Timestep expert | 只以某一timestep区间为局部采样任务、同时有一定全局采样的专家Student。 |
| Teacher consistency | 冻结Teacher对相同加噪输入的预测作为参考，Student预测与之加一致性损失。 |
| Channel-wise Projection | identity初始化的无bias 1×1卷积，在空间位置共享通道映射；本地CIFAR为9层。 |
| Task Vector | `theta_expert − theta_base`，专家相对共同初始化基座的参数差分；不是训练梯度。 |
| Equal Merge | 四支Task Vector各乘0.25后加回共同基座，系数和为1。 |
| Global scale | 将每支Equal权重统一乘s，例如s=.5对应每支.125；只改变后处理合并强度。 |
| P50 | 本项目leading timetable的50步DDIM评价标签。 |
| P100 legacy | endpoint timetable、旧固定stride prev timestep逻辑；有9处错位。 |
| P100 corrected | 沿用100个endpoint采样点，逐步prev使用下一实际采样点，末步用final alpha。 |
| Pooled fine-tuning | 一个Student覆盖四个timestep区间、连续训练80K并保留DeMe目标，但不分支不合并。 |
| L2-SP | 对参数相对初始化点的平方距离正则项；本次λ=1e-6、固定一次组合实验。 |
| Training seed | 初始化、数据顺序、噪声等训练随机状态控制；不同seed才对应不同训练轨迹。 |
| Noise bank | 评价过程中使用的一组固定初始生成latent；同一bank可做固定模型的配对比较。 |
| Optimizer update | 一次真正的optimizer.step；梯度累积的多个microbatch不分别计作有效更新。 |

## 面向课程交付的最终建议

把服务器归档视为可引用的研究证据，不把它直接当成已排版论文。写作前从CSV再生成表格，并在正文明确：复现身份、P50/P100区别、每个模型真实训练范围、合并是否经过筛选、Pooled优化轨迹限制、L2-SP负结果和单seed边界。本机Work负责选取和组织适合课程的材料；不需要本服务器继续训练或生成图像。
