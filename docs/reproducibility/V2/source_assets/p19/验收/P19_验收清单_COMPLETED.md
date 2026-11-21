# P19 验收清单（完成记录）

执行状态：COMPLETE。逐项 evidence 路径与机器记录见主索引和 `data/acceptance.json`。

# P19 验收清单（Luna 实际逐项标记 PASS/FAIL/NOT_APPLICABLE）

## A. 原始资产与方法
- [x] P11 Student SHA `49c480...` 实算一致；337 state tensors + 9 Projection；EMA P11 s=0.5 起点。
- [x] P10 base SHA `7adac8...` 与 B0–B3 四个实际 checkpoint SHA 全部一致；Teacher eval/frozen。
- [x] 从 P10 实际源码核实 EMA 构造参数、逐 optimizer update step 的语义，保存 `resolved_ema_config.json`+source hash。
- [x] A 与 B 的 loss 精确为 `noise + baseKD` 与 `noise + baseKD + 0.25*expertKD`；baseKD 与 expertKD 输出都是 epsilon，无教师梯度。
- [x] λ_expert=0 的 A/B 梯度配对测试 PASS；路由边界 `[0,250),[250,500),[500,750),[750,1000)` PASS。
- [x] 两组相同训练输入、optimizer、LR、EMA、clip、seed；P10 专家特定 t 采样不擅自搬给全时步 Student。

## B. 作业执行
- [x] `tmux` 名称固定为 `deme_p19_stable_kd`；启动命令、时间、stdout/stderr 和心跳记录在新 P19 路径。
- [x] 最坏情况显存/磁盘预检 PASS（或失败并正确停止），未干扰其他 GPU 任务。
- [x] A exactly 2000 update，B exactly 2000 update；没有重复、跳过或伪恢复；各 8000 input events，aggregate hash 相同且匹配预注册。
- [x] 每 500 步可恢复快照包含 raw/EMA/optimizer/scheduler/RNG/cursor；断联自动保持；如进程退出，只从一致 checkpoint 受控恢复。
- [x] 两组都保存 `step2000_raw`（审计）和 `step2000_EMA`（唯一正式评估）；EMA state hash 完整记录。

## C. FID 评估
- [x] A 和 B 的 EMA final 各运行一次 P50-FID50K；不测 raw、不新跑历史基线、不跑 P100。
- [x] 3125 batches ×16 samples，总数 50000，每批 noise hash 与 P11 原始 bank 3125/3125 匹配。
- [x] 50-step leading DDIM eta=0、root EMA scheduler、reference SHA `c19ce1...`、pytorch-fid0.3.0 对齐。
- [x] 报告原始 FID、A FID、B FID、B−A 与 B−历史，正确执行双重优越判据。
- [x] 不将单 seed 微小提升描述为统计显著，也不宣称知识蒸馏本身首次用于 DeMe。

## D. 交付
- [x] `验收/00`～`06` 7 个报告、机器可读 JSON/CSV、训练/评估证据、真实源码 SHA 全部齐全。
- [x] ZIP 中不包含巨大模型和 50K PNG，但登记 Linux 路径、checkpoint hash、图像目录及样本数。
- [x] 交付 ZIP SHA、sidecar、内容完整性二次检验 PASS；不伪称 Windows 同步完成。
- [x] P10–P18 不改写；P16 Gate FAIL、P17 退化、P18 根因未决保持原样；**不启动 P20**。

如果 Stage0 失败，按原始失败类别交付真实失败材料，不跳过失败强行训练。
