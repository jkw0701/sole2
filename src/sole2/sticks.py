"""The sticks of the remote control, for tests in simulation.

``Operator`` moves them every few seconds, for scripts/directions.py (many robots at once) and
scripts/sim2sim.py (one). ``TOUR`` pushes them one after the other, for scripts/live_test.py
and scripts/video.py.
"""

from __future__ import annotations

import torch

AHEAD, BACK, SIDE, TURN = 1.0, 0.5, 0.4, 1.0
"""Full sticks (m/s and rad/s), as in deploy/controller/main.cpp and in training. The left stick
moves in a circle: ahead or back and sideways at once, both are slower. So are sideways and turning:
their shares of the full sticks add up to one at most."""


def fastest(way: torch.Tensor) -> torch.Tensor:
    """Speed (m/s) with the left stick pushed all the way to ``way``, radians to the left of ahead."""
    along, aside = torch.cos(way), torch.sin(way)
    return 1 / torch.hypot(along / torch.where(along > 0, AHEAD, BACK), aside / SIDE)


MOVES = (
    "stand",
    "ahead",
    "ahead and turn",
    "turn",
    "ahead aside",
    "sideways",
    "back aside",
    "back",
)
"""What an operator does, each as often as the others; ``aside`` is diagonally."""
STEERING = MOVES[:4]
"""Driving like a car: never sideways or back."""
LEG = 2.5
"""Seconds that each of the sticks in ``TOUR`` is held."""
TOUR = (
    ("ahead", (0, 1, 0), (0.7, 0, 0)),
    ("back", (0, -1, 0), (-0.5, 0, 0)),
    ("turn right", (0, 0, 1), (0, 0, -1.0)),
    ("right", (1, 0, 0), (0, -0.4, 0)),
    ("ahead left", (-0.7, 0.7, 0), (0.49, 0.28, 0)),
    ("left", (-1, 0, 0), (0, 0.4, 0)),
    ("back right", (1, -1, 0), (-0.35, -0.28, 0)),
    ("ahead, turn right", (0, 0.7, 0.5), (0.49, 0, -0.5)),
    ("turn left", (0, 0, -1), (0, 0, 1.0)),
    ("left, turn left", (-1, 0, -1), (0, 0.2, 0.5)),
)
"""Sticks (left one to the right and up, right one to the right) and the motion they stand for
(ahead and left in m/s, turning left in rad/s), at the default speed. In this order the robot stays
within 2 m of its start: the ground of the tests ends after 4 m."""


def draw(n: int, rng: torch.Generator, moves=MOVES) -> tuple[torch.Tensor, torch.Tensor]:
    """Commands (ahead, left, turning left) of ``n`` operators and which of ``MOVES`` they are."""
    dev = rng.device
    u = lambda low, high: low + (high - low) * torch.rand(n, generator=rng, device=dev)  # noqa: E731
    sign = lambda: 2.0 * torch.randint(2, (n,), generator=rng, device=dev) - 1  # noqa: E731
    allowed = torch.tensor([MOVES.index(k) for k in moves], device=dev)
    move = allowed[torch.randint(len(moves), (n,), generator=rng, device=dev)]

    def one_of(*names: str) -> torch.Tensor:
        return torch.isin(move, torch.tensor([MOVES.index(k) for k in names], device=dev))

    x = torch.where(one_of("back", "back aside"), -u(0.2, BACK), u(0.3, AHEAD))
    x = torch.where(one_of("stand", "sideways", "turn"), 0.0, x)
    y = torch.where(one_of("sideways", "ahead aside", "back aside"), sign() * u(0.2, SIDE), 0.0)
    turn = torch.where(one_of("turn", "ahead and turn"), sign() * u(0.3, TURN), 0.0)
    size = torch.hypot(x / torch.where(x > 0, AHEAD, BACK), y / SIDE).clamp(min=1)
    x, y = x / size, y / size
    return torch.stack([x, y, turn], -1), move


class Operator:
    """New sticks every 2 to 5 s. Whoever is more than ``reach`` from the centre comes back."""

    def __init__(self, n: int, rng: torch.Generator, reach: float = 2.25, moves=MOVES):
        self.n, self.rng, self.reach, self.moves = n, rng, reach, moves
        self.command = torch.zeros(n, 3, device=rng.device)
        self.move = torch.zeros(n, dtype=torch.long, device=rng.device)
        self.since = torch.zeros(n, device=rng.device)
        self.until = torch.zeros(n, device=rng.device)

    def update(self, t: float, offset: torch.Tensor, yaw: torch.Tensor) -> None:
        """``offset``: place of each robot from the centre of its tile, in the world's axes."""

        def leaves(command: torch.Tensor) -> torch.Tensor:
            c, s = torch.cos(yaw), torch.sin(yaw)
            x, y = command[:, 0], command[:, 1]
            out = (c * x - s * y) * offset[:, 0] + (s * x + c * y) * offset[:, 1]
            return (offset.abs().amax(-1) > self.reach) & (out > 0)

        new = (t >= self.until) | (leaves(self.command) & (t >= self.since + 0.5))
        self.since = torch.where(new, t, self.since)
        last = 2 + 3 * torch.rand(self.n, generator=self.rng, device=self.rng.device)
        self.until = torch.where(new, t + last, self.until)
        for _ in range(12):  # draws that lead further out are taken again
            if not new.any():
                break
            command, move = draw(self.n, self.rng, self.moves)
            self.command = torch.where(new[:, None], command, self.command)
            self.move = torch.where(new, move, self.move)
            new = new & leaves(self.command)
