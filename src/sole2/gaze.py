"""Reading the map as in the paper (Sec. 3.3 and K): four lookups at the next touchdowns and four
that go wherever they help.

Nothing tells the policy where the free lookups belong. They learn it from the return, whose
gradient passes through the heights that were read into the places where they were read. That
takes a trainer that has such gradients (``sole2.firstorder``); under PPO they stay untrained.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn

from sole2 import maps
from sole2.maps import RES, X0, to_frame, to_world
from sole2.perception import WIDE_NX, WIDE_NY, WIDE_Y0
from sole2.policy import GLIMPSE, LOOKUPS, PATCH, PROPRIO, QueryHead, Reader

ALL = 2 * LOOKUPS
COARSE = 17 * 11
LOOK = PROPRIO + 3 + 1 + COARSE
READING = 3 + 1 + ALL * (GLIMPSE + 1) + 2 * PATCH
"""252 values, as in the paper."""
HEIGHT, SIGMA, HOLD, SMOOTH, SLOPE = range(5)
"""Channels of a ``View``; the last one is only there for its gradient."""
BLURS = (0.05, 0.15, 0.40)


class GazeHead(QueryHead):
    size = LOOK

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LOOK, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 2 * ALL)
        )
        self.centre[:] = torch.tensor([0.4, 0.0])
        self.extent[:] = torch.tensor([0.8, 0.5])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lookups (n, 8, 2): the next two touchdowns of the feet, then the free ones."""
        return self.centre + self.extent * torch.tanh(self.net(x)).unflatten(-1, (ALL, 2))

    def loss(self, x, landed, known) -> torch.Tensor:
        low, high = self.centre - self.extent, self.centre + self.extent
        target = torch.maximum(torch.minimum(landed, high), low)
        guess = self(x)[:, :LOOKUPS]
        error = F.smooth_l1_loss(guess, target, reduction="none", beta=0.05).sum(-1)
        return (error * known).sum() / known.sum().clamp(min=1)


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur by ``sigma`` metres of maps (n, nx, ny)."""
    r = max(1, round(2.5 * sigma / RES))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device) * RES / sigma) ** 2)
    k = k / k.sum()
    x = F.pad(x[:, None], (r, r, r, r), mode="replicate")
    return F.conv2d(F.conv2d(x, k.view(1, 1, -1, 1)), k.view(1, 1, 1, -1))[:, 0]


@dataclass
class View:
    """The encoder's last map, read by a robot that has walked on in imagination.

    No sensors are simulated there. The map stays as it was, and every imagined scan moves the
    frame in which the policy reads it to where the robot is at that moment.
    """

    values: torch.Tensor  # (5, 80, 50)
    origin: torch.Tensor  # (3,) pose at which it was really scanned
    level: torch.Tensor  # its zero height in the world
    frame: torch.Tensor  # (3,) pose of the scan that the policy has now
    zero: torch.Tensor
    age: torch.Tensor  # of that scan in control steps
    coming: torch.Tensor  # (3,) pose of the scan that is being processed
    coming_zero: torch.Tensor
    coming_age: torch.Tensor
    due: torch.Tensor  # control steps until it is ready, 0 or less if there is none
    next: torch.Tensor  # control steps until the next scan

    @staticmethod
    def prepare(wide: torch.Tensor) -> torch.Tensor:
        """Channels to read from the encoder's height, sigma and affordance (n, 3, 80, 50)."""
        height, sigma, hold = wide.float().unbind(1)
        blurs = [blur(height, s) for s in BLURS]
        return torch.stack([height, sigma, hold, blurs[0], sum(blurs) / len(blurs)], 1)

    def after(self, pose: torch.Tensor, zero: torch.Tensor, slowest: int, every: int) -> View:
        """One control step later, with the robot at ``pose``: as ``Walk`` does it."""
        pose, zero = pose.detach(), zero.detach()
        scan = self.next <= 1
        wait = torch.randint_like(self.due, 1, slowest + 1)
        due = torch.where(scan, wait, self.due - 1)
        coming = torch.where(scan[:, None], pose, self.coming)
        coming_zero = torch.where(scan, zero, self.coming_zero)
        coming_age = torch.where(scan, 0, self.coming_age + 1)
        ready = due == 0
        return replace(
            self, due=due, coming=coming, coming_zero=coming_zero, coming_age=coming_age,
            next=torch.where(scan, every, self.next - 1),
            frame=torch.where(ready[:, None], coming, self.frame),
            zero=torch.where(ready, coming_zero, self.zero),
            age=torch.where(ready, coming_age, self.age + 1),
        )  # fmt: skip

    def read(self, points: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Height, sigma, affordance, blurred height and coverage at ``points`` (n, p, 2)."""
        at = to_frame(to_world(points, self.frame), self.origin)
        u = (at[..., 0] - X0) / (WIDE_NX * RES) * 2 - 1
        v = (at[..., 1] - WIDE_Y0) / (WIDE_NY * RES) * 2 - 1
        covered = ((u.abs() < 1) & (v.abs() < 1)).to(points.dtype)
        x = F.grid_sample(self.values, torch.stack([v, u], -1)[:, None], align_corners=False,
                          padding_mode="border")[:, :, 0]  # fmt: skip
        rise = (self.level - self.zero)[:, None]
        # A sharp map is flat inside its cells and endless at walls. The value is the sharp
        # one; the slope is that of the blurred maps.
        slope = x[:, SLOPE]
        height = x[:, HEIGHT].detach() + slope - slope.detach()
        return (
            height + rise,
            x[:, SIGMA].detach(),
            x[:, HOLD],
            x[:, SMOOTH].detach() + rise,
            covered,
        )


def read(values, points: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The same from a ``View`` or from the maps of robots in the simulator."""
    if isinstance(values, View):
        return values.read(points)
    x = maps.sample(values, points)
    return (x[:, maps.HEIGHT], x[:, maps.SIGMA], x[:, maps.HOLD], x[:, maps.SMOOTH],
            torch.ones_like(x[:, 0]))  # fmt: skip


class FreeReader(Reader):
    def __init__(self) -> None:
        super().__init__()
        self.query = GazeHead()
        x, y = torch.arange(17) * 0.1 - 0.4, torch.arange(11) * 0.1 - 0.5
        coarse = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).view(-1, 2)
        self.register_buffer("coarse", coarse, persistent=False)

    def look(self, proprio, command, age, values):
        """Only the choice of the lookups sees the coarse heights, not the policy."""
        coarse = read(values, self.coarse.expand(len(proprio), -1, -1))[0].detach().clamp(-1, 1)
        x = torch.cat([proprio, command, 5 * age, coarse], -1)
        return x, self.query(x), coarse

    def collect(self, command, age, values, lookups, coarse=None, hold=None) -> torch.Tensor:
        n = len(lookups)
        height, _, _, _, _ = read(values, (lookups[:, :, None] + self.stencil).flatten(1, 2))
        _, sigma, _, smooth, covered = read(values, lookups)
        glimpse = torch.cat(
            [lookups, height.view(n, ALL, 5).clamp(-1, 1),
             torch.stack([smooth.clamp(-1, 1), sigma, covered], -1)], -1,
        )  # fmt: skip
        spots = [x.view(n, 2, -1) for x in read(values, self.feet(lookups))[:3]]
        hold = spots[2] if hold is None else hold.view(n, 2, -1)
        patch = self.patches(spots[0], spots[1], hold)
        return torch.cat([command, 5 * age, glimpse.flatten(1), patch.flatten(1)], -1)
