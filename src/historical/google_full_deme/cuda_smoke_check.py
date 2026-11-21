#!/usr/bin/env python3
"""Bounded one-device CUDA check used immediately before the first training run."""

import json
import time

import torch


started = time.monotonic()
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable in the selected Python environment")
if torch.cuda.device_count() != 1:
    raise SystemExit(f"Expected one CUDA-visible device, found {torch.cuda.device_count()}")

device = torch.device("cuda:0")
name = torch.cuda.get_device_name(device)
free_before, total = torch.cuda.mem_get_info(device)
x = torch.randn((32, 32), device=device, requires_grad=True)
w = torch.randn((32, 32), device=device, requires_grad=True)
loss = (x @ w).square().mean()
loss.backward()
torch.cuda.synchronize(device)
record = {
    "status": "passed",
    "device_index": 0,
    "device_name": name,
    "visible_device_count": torch.cuda.device_count(),
    "free_memory_before_bytes": free_before,
    "total_memory_bytes": total,
    "test_loss": float(loss.detach().cpu()),
    "elapsed_seconds": round(time.monotonic() - started, 3),
}
print(json.dumps(record, sort_keys=True))
