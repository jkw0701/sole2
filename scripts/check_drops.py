"""Drop feet on known shapes and time the simulator.

Usage: python scripts/check_drops.py [NWORLD]
"""

import sys
import time

import numpy as np
import torch

from sole2 import terrain
from sole2.drops import OUTCOMES, DropSim
from sole2.heightgrid import HeightGrid

n = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
tiles = terrain.load(terrain.TRAIN, range(1, 11), [0])
grid = HeightGrid.from_tiles(tiles)
sim = DropSim(grid, n)
rng = torch.Generator("cuda").manual_seed(0)
centres = torch.tensor(tiles.centres.reshape(-1, 2), dtype=torch.float32, device="cuda")
kind = torch.tensor(tiles.kind.reshape(-1), device="cuda")
level = torch.tensor(tiles.level.reshape(-1), device="cuda")
count = torch.zeros(len(terrain.ALL), 10, 4, device="cuda")
torch.cuda.synchronize()
start, batches = time.perf_counter(), 12
for _ in range(batches):
    t = torch.randint(len(centres), (n,), device="cuda", generator=rng)
    xy = centres[t] + (torch.rand(n, 2, device="cuda", generator=rng) - 0.5) * 7.2
    out = sim.sample(xy, rng).outcome.long()
    count.view(-1).index_add_(
        0, (kind[t] * 10 + level[t] - 1) * 4 + out, torch.ones(n, device="cuda")
    )
torch.cuda.synchronize()
rate = batches * n / (time.perf_counter() - start)
total = count.sum((0, 1))
share = (100 * total / total.sum()).tolist()
summary = ", ".join(f"{o} {v:.1f}%" for o, v in zip(OUTCOMES, share, strict=True))
print(f"{rate * 60 / 1e6:.2f} M drops/min; overall: {summary}")
print(f"{'kind':18s}{'hold% at levels 1-2, 5-6, 9-10':34s}tip   fall  slip")
for k in sorted(set(kind.tolist())):
    c = count[k]
    hold = [100 * float(c[a : a + 2, 0].sum() / c[a : a + 2].sum()) for a in (0, 4, 8)]
    rest = (100 * c.sum(0) / c.sum()).tolist()
    print(f"{terrain.ALL[k]:18s}" + "".join(f"{h:9.1f}" for h in hold) + " " * 7
          + "".join(f"{r:6.1f}" for r in rest[1:]))  # fmt: skip
assert np.isfinite(rate)
