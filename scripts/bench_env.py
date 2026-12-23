"""Measure environment-step throughput of a registered mjlab task.

Usage: python scripts/bench_env.py TASK_ID NUM_ENVS [SECONDS]
"""

import sys
import time

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

task, num_envs = sys.argv[1], int(sys.argv[2])
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0

cfg = load_env_cfg(task)
cfg.scene.num_envs = num_envs
cfg.seed = 0
began = time.perf_counter()
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
built = time.perf_counter() - began

dim = env.action_manager.total_action_dim
action = torch.zeros(num_envs, dim, device="cuda:0")
with torch.inference_mode():
    for _ in range(25):  # Settle resets and lazily compiled kernels.
        env.step(action.normal_(0, 0.5))
    torch.cuda.synchronize()
    began, steps, resets = time.perf_counter(), 0, 0
    while time.perf_counter() - began < budget:
        for _ in range(10):
            out = env.step(action.normal_(0, 0.5))
            resets += (out[2] | out[3]).sum()
        steps += 10
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - began

device = wp.get_device("cuda:0")
used = (device.total_memory - device.free_memory) / 2**20
print(
    f"RESULT task={task} envs={num_envs} build={built:.0f}s "
    f"steps/s={steps * num_envs / elapsed:,.0f} ms/step={1e3 * elapsed / steps:.1f} "
    f"resets/env/s={float(resets) / num_envs / (steps * env.step_dt):.2f} gpu={used:,.0f}MiB",
    flush=True,
)
