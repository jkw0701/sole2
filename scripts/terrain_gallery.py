"""Draw every terrain kind at one level as a shaded relief.

Usage: python scripts/terrain_gallery.py OUT.png [LEVEL] [SEED]
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

from sole2.heightgrid import CELL
from sole2.terrain import ALL, BY_NAME, TILE, make_tile

out = sys.argv[1]
level = int(sys.argv[2]) if len(sys.argv) > 2 else 7
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
light = LightSource(azdeg=315, altdeg=50)
fig, axes = plt.subplots(5, 7, figsize=(17.5, 13))
for ax in axes.flat:
    ax.axis("off")
for ax, name in zip(axes.flat, ALL, strict=False):
    h = make_tile(name, level, seed)
    rgb = light.shade(
        np.clip(h, -1, 1).T[::-1], cmap=plt.cm.gist_earth, vmin=-1.2, vmax=1.2,
        vert_exag=1.0, dx=CELL, dy=CELL, blend_mode="soft",
    )  # fmt: skip
    ax.imshow(rgb, extent=(-TILE / 2, TILE / 2, -TILE / 2, TILE / 2))
    k = BY_NAME[name]
    mark = ("†" if k.held_out else "") + ("∗" if k.critical else "")
    ax.set_title(f"{name}{mark}  [{h.min():.2f}, {h.max():.2f}]", fontsize=10)
fig.suptitle(f"level {level}, seed {seed}   († held out, ∗ foothold-critical, [min, max] m)")
fig.tight_layout()
fig.savefig(out, dpi=70)
