# Source / Claim / Evidence Matrix

| 主张或状态 | 状态 | 源文件/论文/真实日志 | 说明 |
|---|---|---|---|
| 固定源码 SHA 对应 DeMe commit 13d74a…24f3 | VERIFIED | `evidence/commit_api.json`; pinned archive; `logs/original_hash_verify.log` | API SHA/tree 与归档固定 URL 对应，原始文件 405/405 hash 一致；不是 `.git` clone。 |
| 原文件保留且未被 patch 覆盖 | VERIFIED | `source/original/`; `evidence/original_files.sha256` | 原始树只读；补丁树分开放置。 |
| 仓库整体可公开再分发 | UNKNOWN | `evidence/repo_license_inventory.txt` | 未找到根 LICENSE/COPYING/NOTICE；vendored Apache headers 不代表全仓许可。 |
| 训练依赖与版本 | VERIFIED / 可运行性 BLOCKED | `source/original/environment.yml:1-21,24-…`; `logs/host_preflight.log` | Python3.9 / torch2.0+cu118 / Accelerate0.33 等写在文件中；本机无已装 torch。 |
| README 环境名错误 | VERIFIED | `source/original/README.md:37-42`; `environment.yml:1` | README 激活 DeMe，环境定义 deme。 |
| 训练脚本上限未准确 break | VERIFIED | 原 `train_unconditional_deme.py:922-932`; patch 与 `logs/cpu_unittest.log` | 原始代码 `>` 后调用 end_training，无循环 break；patch 改 exact limit 并做模拟 N=5。 |
| accumulation scheduler/global_step | VERIFIED 静态 / runtime BLOCKED | patched `deme_contracts.py`; `train_unconditional_deme.py`; HF Accelerate wrapper docs | 只有 sync 且 optimizer 未因 overflow skip 才加步；实际需 torch/Accelerate 实测。 |
| teacher freeze 与 student 反传 | PATCHED / runtime BLOCKED | patched `train_unconditional_deme.py`; `tests/test_contracts.py` | 冻结/no-grad/`loss+kd_loss` 在源代码可见，运行测试 skipped。 |
| task-vector 合并严格失败 | PATCHED / runtime BLOCKED | patched `task_vectors.py:5-27,88-115`; `tests/test_contracts.py` | 键/shape/dtype 检查和 strict load；数值/runtime 测试 skipped。 |
| adapters 对不同 U-Net 宽度可适配 | PATCHED / runtime BLOCKED | original/patched `diffusers/models/unet_2d.py`; adapter unit test | 静态动态通道配置，前向和 state serialization 没有运行。 |
| CPU test results | 7 PASS / 5 SKIP | `logs/cpu_unittest.log`; `tests/test_contracts.py` | Skipped 皆因 PyTorch unavailable，不得算通过。 |
| GPU 与 V100 状态 | BLOCKED / 授权 UNKNOWN | `logs/host_preflight.log` | 无设备节点、`nvidia-smi` exit9；主机/容器/映射原因 UNKNOWN。 |
| Smoke/peak VRAM/秒 update | BLOCKED / UNKNOWN | `GPU_ACCESS_AND_SMOKE.md`; 无训练日志 | 实际 update=0；峰值显存、step time 不存在。 |
| DeMe 论文训练机制/设置 | VERIFIED 文献来源 | [DeMe CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Ma_Decouple-Then-Merge_Finetune_Diffusion_Models_as_Multi-Task_Learning_CVPR_2025_paper.html); [full text](https://arxiv.org/html/2410.06664) | §3 机制、§8 参数、50-step DDIM、5K grid search、50K final FID。 |
| LSUN shell 为 200K/分支且不是论文 20K | VERIFIED 源码/论文 | `source/original/lsun_church_deme.sh:1-14`; DeMe §8 | 不得把二者混写。 |
| MA-BA 新颖性或有效 | NOVELTY_UNRESOLVED / 未验证 | `NOVELTY_DEEP_REVIEW.md`; `MA_BA_GO_NO_GO.md` | 有直接近邻，无实验或创新证明。 |
| C-Line 课程通过 | BLOCKED_NOT_PASSED | `C_GATE_DECISION.md`; no training logs | 论文资格已核实，训练、改进、报告未完成。 |
| R-Line 投稿可行/可录用 | NOT_PASSED | `R_GATE_DECISION.md` | 没有结果；venue 仅规划。 |
| Windows 文件已同步 | NOT DONE | host preflight `/mnt/f=NOT_FOUND` | 仅服务器 tar 包，未声称 Windows 同步。 |

“SOURCE CHECKOUT”不能过度表述为完整 Git clone；source snapshot 可校验，git metadata 缺失。代码运行与学术效果的状态必须和源代码静态修改分开。
