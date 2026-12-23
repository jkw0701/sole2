"""What the simulation around the robot's own code calls a fall."""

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
        data.qpos[2] += floor - min(data.xpos[footing.feet, 2] + footing.centre[2])
        mujoco.mj_kinematics(model, data)
        return footing.sunk(data)

    mujoco.mj_kinematics(model, data)
    assert not stands_at(0.0, 0.0)
    assert not stands_at(0.4, 0.05)  # in the air
    assert not stands_at(1.0, 0.0)  # over the pit, not in it yet
    assert stands_at(1.0, -depth) == falls  # upright on its floor
