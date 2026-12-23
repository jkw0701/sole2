"""The terrain as one regular height grid on the GPU.

Everything that touches the ground reads this grid: contacts, drop labels,
sensors, rewards and terminations. ``heights[i, j]`` is the height at
``(x0 + i * cell, y0 + j * cell)``. Every cell is split into two triangles along
the diagonal from ``(i, j)`` to ``(i + 1, j + 1)``, as in MuJoCo's heightfields.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import warp as wp

from sole2.terrain import CELL, TileSet

BLOCK = 8
"""Cells per side of a coarse block that stores the highest nearby point."""

REACH = 6
"""Cells beyond a block that its stored maximum also covers."""


class HeightGrid:
    def __init__(self, heights: torch.Tensor, x0: float, y0: float, cell: float = CELL):
        if heights.dim() != 2:
            raise ValueError(f"heights must be 2-D, got {tuple(heights.shape)}")
        self.heights = heights.contiguous().float()
        self.x0, self.y0, self.cell = float(x0), float(y0), float(cell)
        self.block_max = _block_max(self.heights)
        wp.init()
        self.wp_heights = wp.from_torch(self.heights)
        self.wp_block_max = wp.from_torch(self.block_max)

    @classmethod
    def from_tiles(cls, tiles: TileSet, device: str | torch.device = "cuda") -> HeightGrid:
        return cls(torch.from_numpy(tiles.heights).to(device), tiles.x0, tiles.y0)

    @property
    def device(self) -> torch.device:
        return self.heights.device

    def index(self, xy: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Cell indices and the fractions within the cell, clamped to the grid."""
        nx, ny = self.heights.shape
        u = ((xy[..., 0] - self.x0) / self.cell).clamp(0, nx - 1 - 1e-3)
        v = ((xy[..., 1] - self.y0) / self.cell).clamp(0, ny - 1 - 1e-3)
        i, j = u.long(), v.long()
        return i, j, u - i, v - j

    def sample(self, xy: torch.Tensor, source: torch.Tensor | None = None) -> torch.Tensor:
        """Height of the collision surface at world points ``xy`` (..., 2)."""
        h = (self.heights if source is None else source).reshape(-1)
        ny = self.heights.shape[1]
        i, j, u, v = self.index(xy)
        k = i * ny + j
        h00, h01, h10, h11 = h[k], h[k + 1], h[k + ny], h[k + ny + 1]
        lower = h00 + u * (h10 - h00) + v * (h11 - h10)
        upper = h00 + v * (h01 - h00) + u * (h11 - h01)
        return torch.where(u >= v, lower, upper)

    def blurred(self, sigma: float) -> torch.Tensor:
        """The heights after a Gaussian blur of ``sigma`` metres, on the same grid."""
        s = sigma / self.cell
        radius = max(1, int(round(4 * s)))
        t = torch.arange(-radius, radius + 1, device=self.device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (t / s) ** 2)
        kernel /= kernel.sum()
        x = self.heights[None, None]
        x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
        x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
        return x[0, 0].contiguous()


def _block_max(heights: torch.Tensor) -> torch.Tensor:
    """Highest vertex in every block of cells, widened by ``REACH`` cells."""
    nx, ny = heights.shape
    pad_x = (-nx) % BLOCK + 1
    pad_y = (-ny) % BLOCK + 1
    x = F.pad(heights[None, None], (REACH, REACH + pad_y, REACH, REACH + pad_x), mode="replicate")
    return F.max_pool2d(x, kernel_size=BLOCK + 1 + 2 * REACH, stride=BLOCK)[0, 0].contiguous()
