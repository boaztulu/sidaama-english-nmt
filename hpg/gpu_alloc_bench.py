"""Time raw GPU memory allocation and kernel launches on the current node (diagnostic, about 10 s).

Used on 2026-11-25 to compare B200 nodes, where NLLB fine-tuning was CPU-bound with an idle GPU
early in each job, with RTX PRO 6000 nodes. Run inside a job:  python hpg/gpu_alloc_bench.py
Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to time the alternative allocator.
"""
import os
import socket
import time

import torch

torch.cuda.init()
torch.empty(1, device="cuda")
name = torch.cuda.get_device_name(0)
sizes = [((i * 7919) % 400 + 8) * 2**20 for i in range(60)]   # 8 MB to 400 MB, varied

torch.cuda.synchronize()
t = time.perf_counter()
for s in sizes:
    a = torch.empty(s, dtype=torch.uint8, device="cuda")
    del a
    torch.cuda.empty_cache()   # return the block, so that the next request calls the driver again
torch.cuda.synchronize()
alloc_ms = (time.perf_counter() - t) / len(sizes) * 1000

y = torch.randn(1000, device="cuda")
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(5000):
    y.add_(1.0)
torch.cuda.synchronize()
launch_us = (time.perf_counter() - t) / 5000 * 1e6

x = torch.randn(32, 128, device="cpu").pin_memory()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(500):
    x.to("cuda", non_blocking=False)
torch.cuda.synchronize()
h2d_us = (time.perf_counter() - t) / 500 * 1e6

print(f"{socket.gethostname()} {name} alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')!r} "
      f"malloc+free {alloc_ms:.2f} ms, launch {launch_us:.1f} us, small copy {h2d_us:.1f} us")
