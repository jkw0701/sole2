"""What the simulation around the robot's own code calls a fall."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from sole2 import terrain
from sole2.heightgrid import HeightGrid
from sole2.mjrobot import Footing, build


def ground(depth: float) -> tuple[np.ndarray, HeightGrid]:
    """Flat, but ``depth`` lower beyond x = 0.5 m."""
    heights = np.zeros((terrain.N, terrain.N), dtype=np.float32)
    x = (np.arange(terrain.N) - terrain.N // 2) * terrain.CELL
    heights[x > 0.5] = -depth
    return heights, HeightGrid(torch.from_numpy(heights), x[0], x[0])


@pytest.mark.parametrize(("depth", "falls"), [(0.3, False), (0.8, True), (1.2, True)])
def test_a_robot_that_stands_in_a_pit_has_fallen(depth, falls):
    heights, grid = ground(depth)
    model = build(heights, np.zeros(2))
    data, footing = mujoco.MjData(model), Footing(model, grid)
    data.qpos[:] = model.key_qpos[0]

    def stands_at(x: float, floor: float) -> bool:
        data.qpos[0] = x
        data.qpos[2] += floor - min(data.xpos[footing.feet, 2] + footing.points[4, 2])
        mujoco.mj_kinematics(model, data)
        return footing.sunk(data)

    mujoco.mj_kinematics(model, data)
    assert not stands_at(0.0, 0.0)
    assert not stands_at(0.4, 0.05)  # in the air
    assert not stands_at(1.0, 0.0)  # over the pit, not in it yet
    assert stands_at(1.0, -depth) == falls  # upright on its floor


@pytest.mark.parametrize("up", [False, True])
def test_steep_stairs_are_no_pit(up):
    """Treads of 30 cm, risers of 26 cm. Upwards the robot takes two at a time. Downwards the
    right foot always stands on the edge of a tread, its middle over the next one."""
    x = (np.arange(terrain.N) - terrain.N // 2) * terrain.CELL
    tread = np.ceil((x - 0.15 + 1e-6) / 0.3).clip(0)
    heights = np.tile((0.26 if up else -0.26) * tread[:, None], (1, terrain.N)).astype(np.float32)
    grid = HeightGrid(torch.from_numpy(heights), x[0], x[0])
    model = build(heights, np.zeros(2))
    footing = Footing(model, grid)
    data = SimpleNamespace(
        xpos=np.zeros((model.nbody, 3)), xmat=np.tile(np.eye(3).ravel(), (model.nbody, 1))
    )
    sole = footing.points - [0, 0, footing.points[0, 2]]

    def puts(foot: int, x: float) -> bool:
        """Swings a foot to ``x`` and stands on it for a while; whether that was a fall."""
        at = np.array([x - footing.points[4, 0], 0.1 - 0.2 * foot, 0.0])
        points = torch.tensor(sole[:, :2] + at[:2], dtype=torch.float32)
        at[2] = float(grid.sample(points).max()) - footing.points[0, 2]
        body, falls = footing.feet[foot], False
        for lift in (0.1, 0.1, 0.1, 0.0, 0.0):
            data.xpos[body] = at + [0, 0, lift]
            falls |= footing.sunk(data)
        return falls

    puts(0, 0.0), puts(1, 0.0)
    for k in range(1, 9):
        ahead = 0.6 * k if up else 0.3 * k + (0.17 if k % 2 else 0.0)
        if ahead < 3.5:
            assert not puts(k % 2, ahead), k
