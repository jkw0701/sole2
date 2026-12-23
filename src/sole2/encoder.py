"""The SOLE encoder: raw LiDAR and depth points to heights and affordance (paper, Sec. 3.2 and K).

Ten times a second it takes one grid of voxel counts and the robot's motion since the
last one, measured by the legs and the gyroscope (the paper's variant with noisy odometry,
Tab. 8). A convolutional GRU remembers what the sensors saw and is shifted by that motion.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from sole2.sensors import (
    VOXEL_NX,
    VOXEL_NY,
    VOXEL_NZ,
    VOXEL_X0,
    VOXEL_XY,
    VOXEL_Y0,
    VOXEL_Z,
    VOXEL_Z0,
)  # fmt: skip

WIDTH = 32
STATE = WIDTH + 2
"""Channels of the encoder's state: the memory, the remembered heights and how sure they are."""


def grid_centres(device: str | torch.device = "cpu") -> torch.Tensor:
    """Centres (112, 80, 2) of the map's cells in the robot's frame."""
    x = VOXEL_X0 + (torch.arange(VOXEL_NX, device=device) + 0.5) * VOXEL_XY
    y = VOXEL_Y0 + (torch.arange(VOXEL_NY, device=device) + 0.5) * VOXEL_XY
    return torch.stack(torch.meshgrid(x, y, indexing="ij"), -1)


def look_up(maps: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinear values (n, c, p) of maps (n, c, 112, 80) at points (n, p, 2) in the frame."""
    u = (points[..., 0] - VOXEL_X0) / (VOXEL_NX * VOXEL_XY) * 2 - 1
    v = (points[..., 1] - VOXEL_Y0) / (VOXEL_NY * VOXEL_XY) * 2 - 1
    at = torch.stack([v, u], -1)[:, None]
    return F.grid_sample(maps.float(), at, align_corners=False, padding_mode="border")[:, :, 0]


def weights(path: str | Path, device: str | torch.device = "cuda") -> dict:
    """What is in the file ``path``. The encoder only convolves, so it may be from another grid."""
    state = torch.load(path, map_location=device, weights_only=True)
    state.pop("centres", None)
    return state


def _conv(a: int, b: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        w = WIDTH
        self.stem = nn.Sequential(_conv(VOXEL_NZ, w), _conv(w, w))
        self.gates = nn.Conv2d(2 * w + 2, 2 * w, 3, 1, 1)
        self.new = nn.Conv2d(2 * w + 2, w, 3, 1, 1)
        self.down0 = nn.Sequential(_conv(w, w), _conv(w, w))
        self.down1 = nn.Sequential(_conv(w, 2 * w, 2), _conv(2 * w, 2 * w))
        self.down2 = nn.Sequential(_conv(2 * w, 4 * w, 2), _conv(4 * w, 4 * w))
        self.up1 = _conv(6 * w, 2 * w)
        self.up0 = nn.Sequential(_conv(3 * w, w), _conv(w, w))
        self.height = nn.Conv2d(w, 2, 1)
        self.hold = nn.Sequential(
            nn.Linear(w + 7, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.register_buffer("centres", grid_centres(), persistent=False)
        z = VOXEL_Z0 + (torch.arange(VOXEL_NZ) + 0.5) * VOXEL_Z
        self.register_buffer("levels", z.view(1, -1, 1, 1))

    def start(self, n: int) -> torch.Tensor:
        """An empty state, in which nothing is sure."""
        return torch.zeros(n, STATE, VOXEL_NX, VOXEL_NY, device=self.centres.device)

    def warp(self, memory: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        """The memory seen from where the robot is now, ``motion`` further on."""
        c, s = torch.cos(motion[:, 2]), torch.sin(motion[:, 2])
        x, y = self.centres[..., 0], self.centres[..., 1]
        c, s = c[:, None, None], s[:, None, None]
        px = motion[:, 0, None, None] + c * x - s * y
        py = motion[:, 1, None, None] + s * x + c * y
        u = (px - VOXEL_X0) / (VOXEL_NX * VOXEL_XY) * 2 - 1
        v = (py - VOXEL_Y0) / (VOXEL_NY * VOXEL_XY) * 2 - 1
        # Coordinates need full precision: half precision would shift the memory by cells.
        at = torch.stack([v, u], -1).float()
        return F.grid_sample(memory.float(), at, align_corners=False, padding_mode="zeros")

    def forward(self, counts: torch.Tensor, motion: torch.Tensor, state: torch.Tensor):
        """One sweep. Returns features (n, 32, 112, 80) and the new state (n, 34, 112, 80).

        ``motion`` (n, 4) is where the robot went since the last sweep: dx and dy in the last
        heading frame, the turn, and the change of the height that map heights refer to.
        """
        x = self.stem(torch.log1p(counts))
        total = counts.sum(1, keepdim=True)
        points = (counts * self.levels).sum(1, keepdim=True) / total.clamp(min=1.0)
        state = self.warp(state, motion)
        h, old, sure = state[:, :WIDTH], state[:, WIDTH : WIDTH + 1], state[:, WIDTH + 1 :]
        old = old / sure.clamp(min=1e-3)
        rise = self.rise(points, (total > 0) * sure.square(), old, motion[:, 3])
        old = (old - rise) * (sure > 1e-3)
        z, r = torch.sigmoid(self.gates(torch.cat([h, x, old, sure], 1))).chunk(2, 1)
        memory = (1 - z) * h + z * torch.tanh(self.new(torch.cat([r * h, x, old, sure], 1)))
        d0 = self.down0(memory)
        d1 = self.down1(d0)
        d2 = self.down2(d1)
        u1 = self.up1(torch.cat([F.interpolate(d2, scale_factor=2.0, mode="nearest"), d1], 1))
        features = self.up0(torch.cat([F.interpolate(u1, scale_factor=2.0, mode="nearest"), d0], 1))
        height, log_var = self.heights(features.detach())
        sure = 0.02 / (0.02 + torch.exp(0.5 * log_var.detach().float()))
        height = height.detach().float()
        return features, torch.cat([memory, torch.stack([sure * height, sure], 1)], 1)

    @staticmethod
    def rise(points, weight, old, guess) -> torch.Tensor:
        """Change (n, 1, 1, 1) of the stance height, from the legs' ``guess`` and the new points.

        Every cell that is remembered and seen again says how much it rose; cells that differ
        by much more than 5 cm hardly count. Over ten sweeps on simulated walks, 70% of this
        and 30% of the legs' measurement drift less than either alone.
        """
        rise = guess = guess[:, None, None, None]
        for _ in range(3):
            gap = old - rise - points
            w = weight / (1 + (gap / 0.05).square())
            total = w.sum((1, 2, 3), keepdim=True)
            rise = rise + (w * gap).sum((1, 2, 3), keepdim=True) / (total + 5.0)
        return guess + 0.7 * (rise - guess)

    def heights(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Height above the stance level and its log-variance, each (n, 112, 80)."""
        out = self.height(features)
        return out[:, 0], out[:, 1].clamp(-10, 2)

    def affordance(self, features, points, yaw, touchdown) -> torch.Tensor:
        """Logits (n, p) that a sole at ``points`` (n, p, 2), turned by ``yaw``, holds.

        ``touchdown`` is (n, p, 5) as in the label model.
        """
        f = look_up(features, points).transpose(1, 2)
        return self._logit(f, yaw, touchdown)

    def affordance_map(self, features: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
        """Probability (n, x, y) of holding for soles along the robot's heading."""
        f = features.permute(0, 2, 3, 1)
        yaw = torch.zeros_like(f[..., 0])
        return torch.sigmoid(self._logit(f, yaw, nominal.expand(*yaw.shape, 5)).float())

    def _logit(self, f, yaw, touchdown) -> torch.Tensor:
        side = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
        return self.hold(torch.cat([f, side, touchdown], -1)).squeeze(-1)

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cuda") -> Encoder:
        model = cls().to(device)
        model.load_state_dict(weights(path, device))
        return model.eval().requires_grad_(False)
