"""The operator that drives simulated robots, and the ranges of the sticks."""

import math
import re
from pathlib import Path

import pytest
import torch

from sole2.sticks import AHEAD, BACK, MOVES, SIDE, STEERING, TOUR, TURN, Operator, draw


def test_draws_are_what_their_names_say():
    command, move = draw(20000, torch.Generator().manual_seed(0))
    x, y, turn = command.T
    assert x.max() <= AHEAD and x.min() >= -BACK and y.abs().max() <= SIDE
    assert turn.abs().max() <= TURN
    size = torch.hypot(x / torch.where(x > 0, AHEAD, BACK), y / SIDE)
    assert 0.99 < size.max() < 1.001
    for i, name in enumerate(MOVES):
        on = move == i
        assert on.float().mean() == pytest.approx(1 / len(MOVES), abs=0.01)
        way = 1 if "ahead" in name else -1 if "back" in name else 0
        assert (torch.sign(x[on]) == way).all()
        assert (y[on] != 0).all() == ("aside" in name or name == "sideways")
        assert (y[on] == 0).all() != ("aside" in name or name == "sideways")
        assert (turn[on] != 0).all() == ("turn" in name)
        assert (turn[on] == 0).all() != ("turn" in name)


def test_steering_never_goes_sideways_or_back():
    command, move = draw(5000, torch.Generator().manual_seed(0), STEERING)
    assert (command[:, 0] >= 0).all() and (command[:, 1] == 0).all()
    assert {MOVES[i] for i in move.unique().tolist()} == set(STEERING)


@pytest.mark.parametrize("moves", [MOVES, STEERING])
def test_the_operator_keeps_robots_on_their_tile(moves):
    n, dt = 256, 0.02
    operator = Operator(n, torch.Generator().manual_seed(3), moves=moves)
    at, yaw, far = torch.zeros(n, 2), torch.zeros(n), 0.0
    changes = 0
    for k in range(3000):
        before = operator.command.clone()
        operator.update(k * dt, at, yaw)
        changes += int((operator.command != before).any(1).sum())
        x, y, turn = operator.command.T
        c, s = torch.cos(yaw), torch.sin(yaw)
        at = at + 1.3 * dt * torch.stack([c * x - s * y, s * x + c * y], -1)  # faster than asked
        yaw = yaw + dt * turn
        far = max(far, float(at.abs().max()))
    assert 2.25 < far < 3.25  # they do get there, and come back well before the tile ends
    assert 60 / 5 < changes / n < 60 / 2 + 10


def test_ranges_are_those_of_the_robots_controller():
    main = (Path(__file__).parents[1] / "deploy/controller/main.cpp").read_text()
    side = {k: float(re.search(rf"\b{k} = ([\d.]+)f", main)[1]) for k in ("BACK", "SIDE", "TURN")}
    assert (side["BACK"], side["SIDE"], side["TURN"]) == (BACK, SIDE, TURN)
    speed = float(re.search(r"float speed = ([\d.]+)f", main)[1])
    for _, (lx, ly, rx), motion in TOUR:
        size = max(1, math.hypot(lx, ly))
        both = max(1, abs(lx / size) + abs(rx))
        ahead, right = ly / size * (speed if ly > 0 else BACK), lx / size / both * SIDE
        assert motion == pytest.approx((ahead, -right, -rx / both * TURN), abs=0.01)
