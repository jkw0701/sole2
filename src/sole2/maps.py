"""The terrain map that the policy reads: heights, uncertainty and affordance.

A map belongs to the pose at which it was scanned: x ahead, y to the left, heights
relative to the stance level. On the robot the SOLE encoder makes it 10 times a
second. Here it is imitated from the true terrain, with errors like the encoder's:
edges that are blurred and out of place, ground that looks like a pit and the reverse,
height offsets and noise, most of which stay at their place on the ground for a second
or two. The policy reads both kinds of maps through the same code.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sole2.drops import patch_points
from sole2.heightgrid import HeightGrid
from sole2.labels import LabelModel

RES = 0.04
X0, NX = -1.00, 60
Y0, NY = -0.80, 40
"""Lower corner in metres and number of cells of the part of the map that is read."""

HEIGHT, SIGMA, SMOOTH, HOLD = range(4)
"""Channels: height, its standard deviation, height blurred by 5 cm, probability of holding."""


def cell_centres(device: str | torch.device) -> torch.Tensor:
    x = X0 + (torch.arange(NX, device=device) + 0.5) * RES
    y = Y0 + (torch.arange(NY, device=device) + 0.5) * RES
    return torch.stack(torch.meshgrid(x, y, indexing="ij"), -1)


def to_world(points: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """Points (n, ..., 2) in the frame of ``pose`` = (n, [x, y, yaw]) to world."""
    shape = (-1,) + (1,) * (points.dim() - 2)
    c, s = torch.cos(pose[:, 2]).view(shape), torch.sin(pose[:, 2]).view(shape)
    x, y = points[..., 0], points[..., 1]
    return torch.stack(
        [pose[:, 0].view(shape) + c * x - s * y, pose[:, 1].view(shape) + s * x + c * y], -1
    )


def to_frame(points: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """World points (n, ..., 2) to the frame of ``pose``."""
    shape = (-1,) + (1,) * (points.dim() - 2)
    c, s = torch.cos(pose[:, 2]).view(shape), torch.sin(pose[:, 2]).view(shape)
    x, y = points[..., 0] - pose[:, 0].view(shape), points[..., 1] - pose[:, 1].view(shape)
    return torch.stack([c * x + s * y, -s * x + c * y], -1)


def smooth(height: torch.Tensor) -> torch.Tensor:
    k = torch.exp(-0.5 * (torch.arange(-3, 4, device=height.device) * RES / 0.05) ** 2)
    k = k / k.sum()
    x = F.pad(height[:, None], (3, 3, 3, 3), mode="replicate")
    return F.conv2d(F.conv2d(x, k.view(1, 1, -1, 1)), k.view(1, 1, 1, -1))[:, 0]


def sample(values: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinear values (n, c, p) of maps (n, c, NX, NY) at points (n, p, 2) of the scan frame."""
    u = (points[..., 0] - X0) / (NX * RES) * 2 - 1
    v = (points[..., 1] - Y0) / (NY * RES) * 2 - 1
    at = torch.stack([v, u], -1)[:, None]
    return F.grid_sample(values, at, align_corners=False, padding_mode="border")[:, :, 0]


class MapReader:
    """The latest map of every robot and the pose it was scanned at."""

    def __init__(self, num_envs: int, model: LabelModel, device: str | torch.device):
        self.model = model
        self.values = torch.zeros(num_envs, 4, NX, NY, device=device)
        self.pose = torch.zeros(num_envs, 3, device=device)
        self.patch = patch_points(torch.zeros(1, 3, device=device))[0]  # (28, 2) about the sole
        self.from_heights = True

    def store(self, ids, height, sigma, hold, pose) -> None:
        """New maps for robots ``ids``; ``hold`` is None if it is to be read from the heights."""
        self.from_heights = hold is None
        hold = torch.zeros_like(height) if hold is None else hold
        self.values[ids] = torch.stack([height, sigma, smooth(height), hold], 1)
        self.pose[ids] = pose

    def read(self, points: torch.Tensor) -> torch.Tensor:
        """Bilinear map values (n, 4, p) at points (n, p, 2) of the scan frame."""
        return sample(self.values, points)

    def hold(self, points: torch.Tensor) -> torch.Tensor:
        """Probability (n, p) that a sole centred at ``points`` along the map's x axis holds."""
        if not self.from_heights:
            return sample(self.values[:, HOLD : HOLD + 1], points)[:, 0]
        n, p, _ = points.shape
        around = (points[:, :, None] + self.patch).view(n, -1, 2)
        patch = sample(self.values[:, HEIGHT : HEIGHT + 1], around).view(n, p, -1)
        with torch.autocast("cuda", dtype=torch.float16):
            logit = self.model(patch)
        return torch.sigmoid(logit.float())


FIELD = 512
"""Cells of 4 cm along each side of the random fields; they repeat after that."""
FIELD_SIZES = (0.25, 0.25, 0.06, 0.20, 0.25, 0.10)
"""Their correlation lengths in metres, in the order in which ``scan`` uses them."""
CHANGE = 25
"""Number of maps (2.5 s) after which the errors at a place are entirely new ones."""


class ImitatedMap:
    """Maps drawn from the true terrain with encoder-like errors.

    The encoder remembers what it saw, so its errors stay at their place on the ground: what
    the policy believes about a stone when it plans a step is still wrong when the foot lands.
    The errors were fitted to those of the encoder ``enc5`` while a policy walked on the
    training kinds at levels 5 to 10. Mean error in cm, encoder / here: upper side of an edge
    13 / 15, lower side 17 / 18, between two edges 27 / 29, other ground 3.3 / 2.5, pits 12 / 8;
    the whole picture is out of place by 3 cm / 3 cm and leans by 1.7 cm per metre.

    In a share ``humps`` of the walks the robot sees a hump under itself for a while. That is
    what a few points on its own legs look like if the filter for them lets them through.
    """

    def __init__(self, grid: HeightGrid, sharp: torch.Tensor, num_envs: int, humps: float = 0.0):
        self.grid, self.sharp = grid, sharp
        self.soft = grid.blurred(0.05)
        self.centres = cell_centres(grid.device).view(-1, 2)
        self.noisy, self.humps = True, humps
        self.fields = self._draw_fields(grid.device)
        self.episode = torch.zeros(num_envs, 10, device=grid.device)
        self.hump = torch.zeros(num_envs, 6, device=grid.device)
        self.age = torch.zeros(num_envs, dtype=torch.long, device=grid.device)
        self.seed = torch.zeros(num_envs, dtype=torch.long, device=grid.device)
        self.reset(torch.arange(num_envs, device=grid.device))

    @staticmethod
    def _draw_fields(device: str | torch.device) -> torch.Tensor:
        """Smooth random fields with mean 0 and variance 1 that repeat without a seam."""
        k = torch.fft.fftfreq(FIELD, RES, device=device) * 2 * torch.pi
        k2 = k[:, None].square() + k[None].square()
        fields = []
        for size in FIELD_SIZES:
            white = torch.fft.fft2(torch.randn(FIELD, FIELD, device=device))
            field = torch.fft.ifft2(white * torch.exp(-0.25 * k2 * size**2)).real
            fields.append((field - field.mean()) / field.std())
        return torch.stack(fields)

    def _fields_at(self, ids: torch.Tensor, world: torch.Tensor) -> torch.Tensor:
        """The slowly changing fields (6, n, p) of robots ``ids`` at world points (n, p, 2)."""
        cell = (world / RES).floor().long()
        phase, part = self.age[ids] // CHANGE, (self.age[ids] % CHANGE).float() / CHANGE
        total = 0.0
        for later, weight in ((0, 1 - part), (1, part)):
            # Every robot, walk and phase reads the fields from another corner.
            mixed = (self.seed[ids] + (phase + later) * 7919) * 104729
            i = (cell[..., 0] + (mixed % FIELD)[:, None]) % FIELD
            j = (cell[..., 1] + (mixed // FIELD % FIELD)[:, None]) % FIELD
            total = total + weight.sqrt()[:, None] * self.fields[:, i, j]
        return total

    def reset(self, ids: torch.Tensor) -> None:
        """Errors that last an episode, above all those of the sensors' mounts."""
        n, dev = len(ids), self.grid.device
        z, u = torch.randn(n, 7, device=dev), torch.rand(n, 3, device=dev)
        self.episode[ids] = torch.stack(
            [
                0.023 * z[:, 0], 0.018 * z[:, 1], 0.017 * z[:, 2],  # shift and turn
                0.006 * z[:, 3], 0.0135 * z[:, 5], 0.0065 * z[:, 6],  # height and slopes
                -0.2 + 0.6 * u[:, 0],  # blur
                0.003 + 0.012 * u[:, 1], 0.2 + 0.6 * u[:, 2],  # noise on open ground, at edges
                torch.exp(0.3 * z[:, 4]),  # scale of the stated uncertainty
            ], -1,
        )  # fmt: skip
        self.age[ids] = torch.randint(CHANGE, (n,), device=dev)
        self.seed[ids] = torch.randint(1 << 30, (n,), device=dev)
        # Humps: place, radius, height, first and last map; half of them are there from the start.
        u = torch.rand(n, 8, device=dev)
        first = self.age[ids] + torch.where(u[:, 0] < 0.5, 0.0, 100 * u[:, 1])
        tall = torch.where(u[:, 2] < self.humps, 0.05 + 0.55 * u[:, 3], 0.0)
        self.hump[ids] = torch.stack(
            [
                0.45 * u[:, 4] - 0.2, 0.5 * u[:, 5] - 0.25, 0.08 + 0.17 * u[:, 6], tall,
                first, first + 5 + 55 * u[:, 7],
            ], -1,
        )  # fmt: skip

    def capture(self, scan: torch.Tensor) -> None:
        """Nothing to record: the terrain stays as it is."""

    def scan(self, ids: torch.Tensor, pose: torch.Tensor, z_ref: torch.Tensor):
        """Height and sigma maps for robots ``ids`` at ``pose``; no affordance of its own."""
        n, dev = len(ids), self.grid.device
        points = self.centres.expand(n, -1, -1)
        world = to_world(points, pose)
        if not self.noisy:
            height = self.grid.sample(world, self.sharp) - z_ref[:, None]
            height = height.view(n, NX, NY)
            return height, torch.full_like(height, 0.005), None
        dx, dy, turn, dz, *slope, blur, level, edge_gain, scale = self.episode[ids].unbind(-1)
        x, y, radius, tall, first, last = self.hump[ids].unbind(-1)
        tall = torch.where((self.age[ids] >= first) & (self.age[ids] < last), tall, 0.0)
        warp_x, warp_y, noise, filled, uneven, hollow = self._fields_at(ids, world)
        self.age[ids] += 1
        jitter = 0.006 * torch.randn(n, 5, device=dev)

        # Everything is a little out of place, and more so in some places than in others.
        seen_from = pose + torch.stack([dx + jitter[:, 0], dy + jitter[:, 1], turn], -1)
        seen = to_world(points, seen_from) + 0.026 * torch.stack([warp_x, warp_y], -1)
        sharp, soft = self.grid.sample(seen, self.sharp), self.grid.sample(seen, self.soft)
        height = sharp + (blur[:, None] + 0.3 * uneven).clamp(0, 1) * (soft - sharp)
        height = height - z_ref[:, None]

        # The depth of pits is uncertain, some of a pit looks like ground and some ground like
        # a pit: each in the few per cent of the area where the field is highest.
        pit = -0.3 + (height + 0.3) * (1 + 0.09 * uneven) * (1 - (4 * filled - 7.6).clamp(0, 1))
        height = torch.where(height < -0.3, pit, height)
        height = height - 0.6 * (4 * hollow - 8.8).clamp(0, 1)

        spread = torch.sqrt(level[:, None] ** 2 + (edge_gain[:, None] * (sharp - soft)) ** 2)
        height = height + spread * noise + (dz + 2 * jitter[:, 2])[:, None]
        for k in (0, 1):
            height = height + (slope[k] + 2 * jitter[:, 3 + k])[:, None] * points[..., k]
        away = (points - torch.stack([x, y], -1)[:, None]).square().sum(-1)
        hump = tall[:, None] * torch.exp(-away / radius[:, None].square())
        height = height + hump
        sigma = torch.sqrt((3.2 * scale[:, None] * spread) ** 2 + (0.8 * hump) ** 2)
        return height.view(n, NX, NY), sigma.view(n, NX, NY), None
