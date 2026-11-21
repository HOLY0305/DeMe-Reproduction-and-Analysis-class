# tmux 与恢复审计

tmux session 固定为 `deme_p19_stable_kd`。启动器 SHA `7d743febdf88415b700c68276a440ab31cd969865a3913a38d123b4fafa26203`；流水线 SHA `0244e448e44ea41241a06edd0689d559d775e965830c6e060450ceecc22b6773`。正式阶段由独立 shell 流水线依次执行 preflight→A→B→A EMA P50→B EMA P50→finalize。命令输出与 heartbeat 保存在 `logs/`。

每 500 个 optimizer updates 原子提交包含 raw Student、EMA、AdamW、LR scheduler、Python/NumPy/CPU/CUDA RNG、step/cursor 与身份/config hash 的快照，并只保留最近两份完整快照；各快照 SHA/step 见 `runs/training/A/checkpoint_registry.jsonl` 与 `runs/training/B/checkpoint_registry.jsonl`。本次训练未要求中断恢复时，恢复记录为空；若发生恢复则 `resume_audit.jsonl` 保存核验记录。训练日志每次更新落盘，状态每 50 updates 更新。

阶段状态与管线日志可交叉核验。输入日志以 checkpoint cursor 截断后续未提交行；不会从新随机流或不同初始化接续。P20 未进入流水线。
