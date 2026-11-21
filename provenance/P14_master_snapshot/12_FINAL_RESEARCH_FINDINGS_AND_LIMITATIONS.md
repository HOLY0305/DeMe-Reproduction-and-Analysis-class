# 最终研究结论、证据边界与限制

## 项目定位

本项目的可证实产出是：**DeMe扩散模型微调的实现复现、基座与采样协议敏感性研究，以及训练阶段正则化组合的实证评估。** 这是对项目内容的归档命名，不代表完成了原论文数值严格复现或证明了原创算法。

## 已经由真实实验支持的观察

1. **DeMe训练、EMA checkpoint、Task Vector合并和CIFAR生成评估链路已实际跑通。** Google non-EMA Full DeMe四支各20K，EMA基座Full DeMe四支各20K；另有Pooled 80K和L2-SP-DeMe四支各20K真实训练。核心配置、分支状态、权重哈希和结果JSON见本目录的run records与`data/`。
2. **同一评价协议下，本地Full DeMe改善了Google non-EMA基座。** P50 FID从Raw 13.363528到Equal 9.640909；后处理筛选候选9.237117，scale-matched .75对照9.151351。后两者含合并候选选择，不等于未筛选的训练方法效果。
3. **同一固定EMA专家集合的合并强度影响质量。** P50的预设scale=.5在独立50K确认得到5.408983，相比Equal 6.673130低；该结果只适用于这一模型集合、采样协议和单训练轨迹，不说明`.5`普适最优。
4. **P100实现会改变模型相对排序。** EMA Raw/Equal在P100 legacy分别为4.393660/4.731531；corrected分别为5.610439/5.444441。legacy端点schedule有9处prev-index错位；corrected消除错位后排序由Raw优于Equal变为Equal略优。两者是不同评估协议，不能混为一种P100。
5. **本次共享Pooled轨迹没有达到DeMe结果。** EMA Pooled 80K为P50 8.031946、corrected P100 6.798355，均高于对应EMA Raw和DeMe Equal。但只有一条训练seed；共享连续optimizer/scheduler状态与四个独立20K专家训练并非完全相同，所以只支持“这条Pooled轨迹落后”。
6. **固定L2-SP确实进入训练并缩小Task Vector，但没有改善匹配系数的FID。** λ=1e-6时P50 Equal 6.958768（原Equal 6.673130）；P50 scale=.5为5.840133（原scale=.5 5.408983）；corrected P100 Equal 5.714433（原Equal5.444441）。Task Vector范数明显缩小但质量变差。该负结果只覆盖本次固定系数、基座、seed和实现。

## 不支持的主张

- **没有严格复现论文Table 1 DeMe FID=3.51。** 本地最好正式结果5.408983属于VainF EMA Full DeMe经独立选定全局scale=.5后的P50结果；基座、projection适配、训练权重和论文row-specific采样/FID细节并未证明相同。它不能替换论文3.51。
- **不能把Table 1原始DDPM 4.42直接当成本地Google non-EMA P50预期。** 本地Raw为13.363528；论文行引用来源与真实权重、采样器和FID实现细节尚不足以确认。P7固定噪声代码对照与Reference stats对照没有发现足以解释8.94差值的具体错误。
- **不能将non-EMA与EMA差异归因于EMA averaging。** 两个公开权重没有被证明是同一训练时点配对权重；不是严格单变量实验。
- **不能宣称强基座普遍削弱DeMe。** EMA Equal的收益较小，但缩放后的DeMe仍有改善；每个基座只有一条Full训练轨迹。
- **不能宣称B0是有害专家。** 先前 `[0,.25,.25,.25]` 同时去掉B0和缩小系数总和；scale-matched、B0-off normalized对照未支持B0特异删除优越。
- **不能宣称MA-BA普遍无效，也不能说测试的Merge-aware已成功。** 在线四臂单训练轨迹下，Equal10.731214、fixed skew10.748534、local loss10.837488、merge-aware10.799407；Merge-aware信号采样开销大，分支排序证据不稳定。静态Skew相对Equal只改善0.0511。证据否定的是当前实现已显示优势，而不是整个资源分配问题。
- **不能以单个Pooled或单个L2-SP设置推广普遍规律。** 本项目没有跨多个独立训练seed的方差估计。
- **合并scale选择不是已证明的新训练算法；L2-SP+DeMe也不是已证明有效的原创方法。** P13是一次有理论动机的已有正则化组合和负结果。

## 原论文复现状态

已忠实保留或直接沿用的关键方法成分：四个timestep区间专家、从同一基座初始化、`p=.4`全局/局部timestep混采、噪声预测损失、冻结Teacher consistency、Channel-wise Projection、EMA、Task Vector合并，以及CIFAR 20K/分支与batch64的研究设置。Full运行确实训练了全U-Net主干和Projection，不再是早期Adapter-only。

已确认的本地适配或未确认差异：CIFAR本地使用9层Projection、总参数36,237,827，对论文报告约36.80M有差距；论文具体CIFAR Projection层位/通道没有公开到可逐层复核程度。训练源码是锁定官方代码上的本地patch与overlay；需要将scheduler、梯度累积/停止/恢复、严格merge校验和评估路径按源码差异表描述。FID基于本地train split reference和pytorch-fid0.3.0。论文Table 1 4.42的权重与row-specific协议仍UNKNOWN。

因此最准确的标签是：**使用官方DeMe代码与核心方法的CIFAR-adapted full-finetuning复现，并完成了本地正式基线与后续敏感性实验；不是原论文FID数值的严格复现。**

## FID不确定性与因果限制

所有50K差值都是固定模型、固定reference和对应生成协议下的点估计。Noise-bank配对可以控制生成抽样噪声；bootstrap区间仅条件于已训练模型，不能代替训练seed方差。4,992/5K候选结果是探索值；如果曾用于选择merge权重，后续50K确认仍只能解释为预先锁定的独立bank确认，而不能产生跨训练轨迹保证。

协议间差值尤其敏感：P50、P100 legacy和P100 corrected各自独立。即使两个协议都叫DDIM，timestep集合和`prev_timestep`更新规则不同；因此不能把横向FID变化简单归因于采样步数。

## 需要让课程材料保留的负结果和限制

- MA-BA当前Merge-aware在一个在线训练seed未胜过Equal，且utility生成成本占预算很高；方向暂停，不等于所有动态资源分配都不可行。
- Pooled预算近似匹配但不是完全相同的优化器历史；epoch尾部有102个仅累计一个microbatch的更新。
- L2-SP固定λ实测压小Task Vector但FIDs更差；它是负结果，应与DeMe基线并列报告。
- `google/ddpm-cifar10-32`与VainF EMA来源没有严格配对证明；不要把基座比较写成EMA因果分析。
- 论文Table 1中4.42/3.51、Projection CIFAR逐层配置、FID真实集预处理、DeMe最终合并系数的公开细节仍有限。
- CIFAR数据源license字段历史manifest记为unknown；提交前应按课程要求正确引用数据和模型来源，不要将未知写成已确认许可。

## 项目完成边界

本服务器归档只保存既有科研证据、必要脚本副本、文档和机器可读数据。课程论文、实验报告最终排版、PPT与答辩内容由本机Work利用本归档整理；本归档不新设计实验，也不安排后续训练。
