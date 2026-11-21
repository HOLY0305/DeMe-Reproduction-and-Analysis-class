# 工程问题与修复证据

|问题/时间|发现和根因状态|解决或处理|对结果的影响/证据|
|---|---|---|---|
|P05 package/network阻断|默认conda/代理网络不可达，CPU环境缺PyTorch；原P0.5 GPU无设备节点。根因按当时日志明确为访问限制，不是训练代码错误。|按任务边界停止重试；后续在可用P06运行环境中继续。|P05没有训练或FIDs；环境与GPU字段UNKNOWN。`P05_GATE_DECISION.md`。|
|官方trainer stop/update/accumulation语义|静态审计发现`>`终止条件、epoch sizing、overflow step和EMA计数的潜在错误路径。|补丁使用有效optimizer update计数、明确停止、梯度溢出不推进step/EMA；完善step/save。|这些是工程修复；P06R CPU/checkpoint contracts和后续真实step日志验证范围不同。P05/P06/P06R源码与报告。|
|原task-vector merge风险|官方旧逻辑对不一致key可能跳过、zip静默截断；初始merge可能覆盖base/output。|本地补丁检查key/shape/dtype、长度、系数和严格load；Full overlay记录公式误差。|影响融合完整性；现有正式merge的检查误差约4.77e-7。`task_vectors.py`,`merge.py`。|
|CIFAR Projection配置适配|默认硬编码13投影包含六stage/512通道，不适用于四stage CIFAR U-Net。论文CIFAR逐层结构未提供充分证据。|按实际CIFAR config动态插入9层；没有为凑36.80M加层。|留下明确差异：本地36.237827M vs论文36.80M。不是已证实遗漏层。P7结构审计、P10 config/manifest。|
|Full vs adapter-only身份混用风险|最初trainer中主干冻结，491,520 adapter参数可训练；不能代表公开Full training path。|P10新Full overlay令完整U-Net和Projection参与优化，保留adapter-only checkpoint历史。|Adapter-only 10.487937与Full9.237117不能单因素归因；scheduler、seed等也不同。P3/closure结果。|
|Google `.bin`/`.safetensors`序列化|两种文件hash不同，容易误判权重不一致。|使用manifest记录文件身份；328张量逐张量相同。|未发现模型数值版本差异。`model_manifest.json`及P7报告。|
|VainF attention键名|source权重与本地Diffusers注意力参数名不同。|转换`to_q/k/v/to_out.0`到`query/key/value/proj_attn`对应名称，再strict load/reload exact。|无隐式随机初始化；转换权重hash保存。EMA base manifest。|
|Projection前向是否改变Raw|将adapter模块加入模型可能导致Raw对照失真。|identity初始化后固定输入probe数值完全相同；P11 scale0也验证输出相同。|支持base函数等价；记录于P10/P11 manifest。|
|P100 `prev_timestep`错位|endpoint spacing非等间隔；部分scheduler实现仍用固定stride。|P11仅修step的prev索引，保持同100点和其他配置，corrected transition mismatch=0。|legacy旧结果保留；corrected产生明显不同图像和FID排序，禁止合并协议。P11 sampler audit。|
|分支训练恢复/GPU共享|中间阶段有GPU共享占用、等待、单支OOM/恢复记录；没有终止他人进程。|使用现有checkpoint恢复，按获准UUID；只继续缺少分支。|正式完成状态来自各branch status，不从共享卡显存推断训练peak。MA-BA早期恢复细节在PROGRESS。|
|评估导入/权重对象格式，P13后处理|P13一次merge/evaluation导入缺少DDPMPipeline；后续又发现部分checkpoint是`UNet2DModel`对象而非纯dict。|修复import；先取`.state_dict()`再strict load。|错误发生在正式生成之前，没有改训练权重/历史PNG。P13 `evaluation_recovery_notes.txt`。|
|Pooled epoch尾梯度累积|3,125 microbatch/epoch不能被4整除。|没有改动算法；报告102个epoch尾部小batch更新和累计样本差异。|影响“effective batch=64”的精确解释；不影响更新总数80K。P12日志。|
|FID结果metadata命名|部分JSON用`fid_50k`，后续统一脚本用`fid`；简单搜索可能漏数。|归档脚本按主键识别`fid`,`fid_50k`,`fid_5k`，保留原JSON。|原始结果未修改；总表包含样本数与源路径。|
|Windows/NFS交接|历史工作区曾出现挂载不可用/stale handle。|不改挂载配置；以Linux原始资产和精简zip交接。|当前P14挂载结果在最终索引记录；不影响服务器归档。|

## 未确认而不冒充修复

- 论文FID reference/图像预处理及4.42 row-specific执行配置：仍UNKNOWN。
- 论文CIFAR Projection完整层位/通道：公开资料不足。
- Pooled与DeMe optimizer轨迹完全公平：结构上不等价。
- EMA/non-EMA严格配对时间点：未证明。
- P13进程峰值显存：没有可靠进程峰值记录；共享整卡used不可归因。
