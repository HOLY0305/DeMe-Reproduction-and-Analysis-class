# 00｜DeMe 共享更新与尺度成本实验验收索引

## 完成状态

**COMPLETE**。本轮沿用上一轮冻结的 17 点候选计划；13 个新增探索候选全部完成，两个策略赢家均完成规定的 P50 FID-50K 确认。后台流水线于 2026-11-25 19:38（Asia/Hong_Kong）结束；GPU4 tmux 会话已正常退出。未进行训练；E1 结果复用，E2 按不可辨识结论未执行；未扩展候选集合。

本轮新增 64,896 张探索图像及 50,000 张确认图像。探索固定为 4,992 张、batch 16、seed 20261109；确认固定为 50,000 张、batch 16、seed 20261024。全部本轮 GPU 生成/确认仅使用物理 GPU4（UUID `GPU-3a7025c4-24ad-b208-05dc-1ce06408a8aa`）；未使用 GPU0 或其他设备。最终执行状态副本见 [`data/execution_state_final.json`](data/execution_state_final.json)。

## 主要结果

| 搜索范围 | screen 候选数 | 最佳探索候选 | 4,992 张探索 FID | 50K 确认 FID | 确认方式 |
|---|---:|---|---:|---:|---|
| 固定相对权重一维尺度 | 5 | `scale_s0.5`, `[0.125]*4` | 10.247107900 | 5.408982766483007 | 严格身份/协议匹配，复用历史 P20 |
| 冻结受限多维17点集合 | 17 | `transfer_b3_to_b1`, `[0.125,0.25,0.125,0.0]` | 10.084852286 | 5.270170123987612 | 本轮 GPU4 新确认 |

多维赢家相对一维赢家的确认 FID 差为 **-0.138812643**。这一结论限于预设受限 17 点集合，不能解释为 DeMe 原作者完整搜索或整个连续权重空间的最优性。完整五点尺度曲线、成本、解释边界和科研结论见 [`02_E3最终结果与结论.md`](02_E3最终结果与结论.md)；纠正和身份审计见 [`01_纠正与身份核对.md`](01_纠正与身份核对.md)。

## 文件导航

- [`data/results.csv`](data/results.csv)：17 个候选的权重、模型身份、协议、FID、耗时与复用状态。
- [`data/confirmations.csv`](data/confirmations.csv)：两策略 winner 的独立 50K 确认、噪声配对与来源。
- [`data/search_cost_summary.csv`](data/search_cost_summary.csv)：候选数、逻辑/新增图像数和计算成本。
- [`data/frozen_execution_plan.json`](data/frozen_execution_plan.json)：原冻结计划、设备 UUID 和源码 SHA256。
- [`data/new_merge_registry.json`](data/new_merge_registry.json)：13 个新合并模型的权重、文件和 state 哈希登记；不包含 checkpoint 文件。
- [`data/noise_pairing_audit.json`](data/noise_pairing_audit.json)、`data/s075_identity_audit.json`：噪声 bank 与 s=0.75 状态身份核验。
- [`data/source_evidence_manifest.csv`](data/source_evidence_manifest.csv)：复用与新证据的 SHA256/文件尺寸登记。
- [`evidence/new_evaluations/`](evidence/new_evaluations/)：13 个新增探索以及唯一新增 50K 确认的原始 JSON、噪声哈希和运行日志。
- [`evidence/reused/`](evidence/reused/)：P11/P20历史结果、P20确认结果与共用噪声证据，以及E1/E2/P5/P06审计证据。
- [`scripts/run_pipeline_gpu4.sh`](scripts/run_pipeline_gpu4.sh)、[`scripts/run_e3_gpu4.py`](scripts/run_e3_gpu4.py)、[`scripts/run_gpu4_sampling.py`](scripts/run_gpu4_sampling.py)、[`scripts/pinned_evaluate_and_merge_gpu4.py`](scripts/pinned_evaluate_and_merge_gpu4.py)：实际执行入口、编排器、P50采样器与固定评估/合并helper。
- [`figures/fid_vs_search_cost.svg`](figures/fid_vs_search_cost.svg)：可编辑矢量图。
- [`logs/tmux_stdout.log`](logs/tmux_stdout.log)：后台流水线stdout日志。

## 实际启动方式

本轮实际由 tmux 会话 `deme_gpu4_cont_20261124` 启动，入口脚本将 `CUDA_VISIBLE_DEVICES=4` 后调用冻结编排器。对应启动形式记录如下（任务已完成，以下为复现入口，不应在验收时重新启动）：

```bash
tmux new-session -d -s deme_gpu4_cont_20261124 \
  'bash deliverables/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124/验收/scripts/run_pipeline_gpu4.sh > deliverables/DEME_SHARED_SCALE_COST_GPU4_CONT_20261124/验收/logs/tmux_stdout.log 2>&1'
```

验收 ZIP 不含模型 checkpoint、生成 PNG、FID 输入图片、Python bytecode 或大型样本资产。ZIP 的 SHA256 写在 ZIP 同目录 `.sha256` 文件中。

公开副本中的服务器账号路径已将账号名统一替换为 `researcher`；路径结构和实验数值保留，本地原始记录未修改。
