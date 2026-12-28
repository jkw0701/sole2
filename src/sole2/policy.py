"""The policy's networks: query head, actor and their training (paper, Sec. 3.3 and K).

The actor is trained with PPO. The query head predicts where the feet will land;
it is trained by regression on where they did land, and the actor reads the map there.
"""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from torch import nn

from sole2.maps import HEIGHT, HOLD, SIGMA, SMOOTH, sample, to_frame

FRAME, HISTORY = 93, 10
"""One step of proprioception and the number of steps the policy sees (0.2 s)."""
PROPRIO = FRAME * HISTORY
COARSE = 21 * 15
QUERY = PROPRIO + 3 + 1 + COARSE
"""Query head input: proprioception, command, age of the map, coarse heights."""
LOOKUPS = 4
"""Next touchdown of the left and right foot, then the one after of each."""
GLIMPSE, PATCH = 9, 84
READING = 3 + 1 + COARSE + LOOKUPS * GLIMPSE + 2 * PATCH


class QueryHead(nn.Module):
    size = QUERY

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(QUERY, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 2 * LOOKUPS),
        )  # fmt: skip
        # From 0.8 m behind to 1.2 m ahead: a robot that walks back has to see its next steps, too.
        self.register_buffer("centre", torch.tensor([0.2, 0.0]))
        self.register_buffer("extent", torch.tensor([1.0, 0.65]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Landing points (n, 4, 2) in the frame of the map, inside the box it covers."""
        return self.centre + self.extent * torch.tanh(self.net(x)).unflatten(-1, (LOOKUPS, 2))

    def loss(self, x: torch.Tensor, landed: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        low, high = self.centre - self.extent, self.centre + self.extent
        target = torch.maximum(torch.minimum(landed, high), low)
        error = nn.functional.smooth_l1_loss(self(x), target, reduction="none", beta=0.05).sum(-1)
        return (error * known).sum() / known.sum().clamp(min=1)


class Reader(nn.Module):
    """Decides where to look on the map and collects what the actor reads there.

    Training, simulation tests and the robot all run this code.
    """

    def __init__(self) -> None:
        super().__init__()
        self.query = QueryHead()
        x, y = torch.arange(21) * 0.1 - 0.8, torch.arange(15) * 0.1 - 0.7
        k = torch.arange(-3, 4) * 0.05
        spots = torch.stack(torch.meshgrid(k, k, indexing="ij"), -1).view(-1, 2)
        # Of equally good spots the nearest wins; the corners beyond 15 cm are left out.
        cost = 0.1 * spots.norm(dim=-1) / 0.15
        cost[spots.norm(dim=-1) > 0.151] = 10.0
        stencil = 0.05 * torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        for name, value in (
            ("coarse", torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).view(-1, 2)),
            ("spots", spots),
            ("inner", (spots.abs().amax(-1) < 0.11).nonzero()[:, 0]),
            ("spot_cost", cost),
            ("stencil", stencil),
        ):
            self.register_buffer(name, value, persistent=False)

    def look(
        self, proprio, command, age, values
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Input of the query head, its lookups (n, 4, 2) and the coarse view (n, 315)."""
        coarse = sample(values, self.coarse.expand(len(values), -1, -1))[:, HEIGHT].clamp(-1, 1)
        x = torch.cat([proprio, command, 5 * age, coarse], -1)
        return x, self.query(x), coarse

    def feet(self, lookups: torch.Tensor) -> torch.Tensor:
        """Spots (n, 98, 2) around the next touchdown of each foot."""
        return (lookups[:, :2, None] + self.spots).flatten(1, 2)

    def collect(self, command, age, values, lookups, coarse, hold=None) -> torch.Tensor:
        """The actor's map input; ``hold`` (n, 98) replaces the map's own affordance."""
        n = len(values)
        near = sample(values, (lookups[:, :, None] + self.stencil).flatten(1, 2))
        near = near.view(n, 4, LOOKUPS, 5)
        glimpse = torch.cat(
            [lookups, near[:, HEIGHT].clamp(-1, 1), near[:, SMOOTH, :, :1].clamp(-1, 1),
             near[:, SIGMA, :, :1]], -1,
        )  # fmt: skip
        spots = sample(values, self.feet(lookups)).view(n, 4, 2, self.spots.shape[0])
        hold = spots[:, HOLD] if hold is None else hold.view(n, 2, -1)
        patch = self.patches(spots[:, HEIGHT], spots[:, SIGMA], hold)
        return torch.cat([command, 5 * age, coarse, glimpse.flatten(1), patch.flatten(1)], -1)

    def patches(self, height, sigma, hold) -> torch.Tensor:
        """What is read around the next touchdown of each foot (n, 2, 84) from its 49 spots."""
        best = (hold - self.spot_cost).topk(3, -1).indices
        return torch.cat(
            [
                height[..., self.inner].clamp(-1, 1), sigma[..., self.inner],
                hold[..., self.inner], self.spots[best].flatten(2), hold.gather(-1, best),
            ], -1,
        )  # fmt: skip


class Landings:
    """Query inputs of some robots together with the touchdowns that followed them."""

    def __init__(self, robots: int, slots: int, device: str | torch.device, size: int = QUERY):
        self.robots, self.slots = robots, slots
        self.x = torch.zeros(slots, robots, size, device=device)
        self.pose = torch.zeros(slots, robots, 3, device=device)
        self.landed = torch.zeros(slots, robots, LOOKUPS, 2, device=device)
        self.count = torch.zeros(slots, robots, 2, dtype=torch.long, device=device)
        self.open = torch.zeros(slots, robots, dtype=torch.bool, device=device)
        self.recorded = 0

    def record(self, x: torch.Tensor, pose: torch.Tensor) -> None:
        k = self.recorded % self.slots
        self.x[k], self.pose[k] = x[: self.robots], pose[: self.robots]
        self.count[k], self.open[k] = 0, True
        self.recorded += 1

    def touchdown(self, feet: torch.Tensor, landed: torch.Tensor) -> None:
        """World positions (n, 2, 2) of the left and right foot, and which just landed."""
        feet, landed = feet[: self.robots], landed[: self.robots]
        write = self.open[..., None] & landed & (self.count < 2)
        poses = self.pose.flatten(0, 1)
        local = to_frame(feet.expand(self.slots, -1, -1, -1).flatten(0, 1), poses)
        which = torch.arange(2, device=feet.device) + 2 * self.count.clamp(max=1)
        index = which[..., None].expand(-1, -1, -1, 2)
        old = self.landed.gather(2, index)
        new = torch.where(write[..., None], local.view_as(old), old)
        self.landed.scatter_(2, index, new)
        self.count += write

    def close(self, ids: torch.Tensor) -> None:
        """The episode of robots ``ids`` ended: later touchdowns belong to another walk."""
        self.open[:, ids[ids < self.robots]] = False

    def sample(self, size: int, min_age: int):
        """Random pairs recorded at least ``min_age`` records ago; None while there are none."""
        ready = min(self.recorded, self.slots) - min_age
        if ready <= 0:
            return None
        back = torch.randint(min_age, min_age + ready, (size,), device=self.x.device)
        k = (self.recorded - 1 - back) % self.slots
        r = torch.randint(self.robots, (size,), device=self.x.device)
        order = torch.arange(LOOKUPS, device=self.x.device)
        known = self.count[k, r][:, order % 2] > order // 2
        return self.x[k, r], self.landed[k, r], known


class SoleActor(MLPModel):
    """Compresses the map readings to 32 values and joins them with the proprioception."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.compress = nn.Sequential(
            nn.Linear(self.obs_dim - PROPRIO, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 32), nn.ELU(),
        )  # fmt: skip

    def _get_latent_dim(self) -> int:
        return PROPRIO + 32

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        x = super().get_latent(obs, masks, hidden_state)
        return torch.cat([x[..., :PROPRIO], self.compress(x[..., PROPRIO:])], -1)
