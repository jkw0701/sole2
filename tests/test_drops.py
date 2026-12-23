"""Foot drops on shapes where the right answer is known."""

import numpy as np
import pytest
import torch

import sole2.drops as D
from sole2.heightgrid import CELL, HeightGrid

N = 1024


@pytest.fixture(scope="module")
def edge():
    """Level ground that ends in a 0.6 m drop at x = 3 m."""
    h = np.zeros((241, 241), np.float32)
    h[121:] = -0.6
    return D.DropSim(HeightGrid(torch.from_numpy(h).cuda(), 0.0, 0.0), N)


def _nominal(sim, x, yaw=0.0, friction=(0.5, 1.0), push=0.15, y=3.0):
    rng = torch.Generator("cuda").manual_seed(0)

    def u(a, b):
        return a + (b - a) * torch.rand(N, device="cuda", generator=rng)

    where = torch.stack([torch.full((N,), x).cuda(), u(y - 0.5, y + 0.5), torch.full((N,), yaw).cuda()], -1)  # fmt: skip
    touchdown = torch.tensor(D.NOMINAL_TOUCHDOWN, device="cuda").expand(N, 5).clone()
    physics = torch.stack([u(*friction), u(25, 45), u(-np.pi, np.pi), u(0, push)], -1)
    return sim.run(where, touchdown, physics, torch.full((N,), 0.3, device="cuda"))


def _share(drops, outcome):
    return float((drops.outcome == outcome).float().mean())


def test_level_ground_holds(edge):
    assert _share(_nominal(edge, 1.5), D.HOLD) > 0.99


def test_over_the_pit_falls(edge):
    # The stance point, 0.3 m behind, is still on the upper ground.
    drops = _nominal(edge, 3.25)
    assert (drops.z_ref == 0).all() and _share(drops, D.FALL) > 0.99


def test_the_same_spot_holds_for_a_robot_already_standing_in_the_pit(edge):
    drops = _nominal(edge, 3.4)
    assert (drops.z_ref < -0.59).all() and _share(drops, D.HOLD) > 0.99


def test_toe_overhang_holds_until_the_ankle_loses_support(edge):
    # The toe is 10 cm ahead of the foot centre, the ankle 3.9 cm behind it.
    hold = [_share(_nominal(edge, 3.0 - 0.102 + over), D.HOLD) for over in (0.03, 0.07, 0.20)]
    assert hold[0] > 0.95 and hold[1] > 0.9 and hold[2] < 0.05


def test_only_the_toe_on_the_ground_fails(edge):
    assert _share(_nominal(edge, 3.0 + 0.06, yaw=np.pi), D.HOLD) < 0.05


def test_outcomes_do_not_depend_on_where_or_which_way(edge):
    a, b = (_share(_nominal(edge, 1.5, yaw, friction=(0.3, 0.5), push=0.3), D.HOLD) for yaw in (0.0, 2.0))  # fmt: skip
    assert abs(a - b) < 0.05


def test_patch_reads_heights_in_the_sole_frame(edge):
    drops = _nominal(edge, 3.0 - CELL / 2, yaw=0.0)
    patch = drops.patch[0].view(7, 4)
    # The 2 cm blur leaves the first point past the edge at -0.46 m.
    assert patch[:3].abs().max() < 0.05 and (patch[5:] < -0.55).all()
    left = _nominal(edge, 3.0 - CELL / 2, yaw=np.pi / 2).patch[0].view(7, 4)
    # Facing +y, the drop at larger x is on the right: smaller y in the sole frame.
    assert (left[:, 0] < -0.5).all() and left[:, 3].abs().max() < 0.05


def test_support_width_tells_lines_from_areas(edge):
    """A foot flat on the ground stands on its full width, one across a ridge on a line."""
    _nominal(edge, 1.5)
    pos, rot = _foot(edge)
    width = edge._support_width(pos, rot)
    assert (width > 0.035).all() and (width < 0.075).all()
    h = np.zeros((241, 241), np.float32)
    h[60] = 0.1
    sim = D.DropSim(HeightGrid(torch.from_numpy(h).cuda(), 0.0, 0.0), N)
    drops = _nominal(sim, 60 * CELL - 0.03, push=0.0)
    line = sim._support_width(*_foot(sim)) < D.LINE
    level = drops.outcome == D.HOLD
    assert not (line & level).any()


def _foot(sim):
    import warp as wp

    pos = wp.to_torch(sim.d.xpos)[:, sim.foot]
    return pos, wp.to_torch(sim.d.xmat)[:, sim.foot].view(-1, 3, 3)


def test_a_foot_overhanging_an_edge_stays_where_it_landed(edge):
    """The edge pushes along the sole's normal, so a held foot does not creep outward."""
    import warp as wp

    for over in (0.03, 0.05, 0.07):
        drops = _nominal(edge, 3.0 - 0.102 + over, friction=(0.6, 1.0), push=0.0)
        pos, rot = _foot(edge)
        centre = pos + rot @ edge.centre
        slide = (centre[:, :2] - wp.to_torch(edge.first)[:, :2]).norm(dim=-1)
        assert _share(drops, D.HOLD) > 0.95, over
        assert slide.quantile(0.9) < 0.03, (over, float(slide.quantile(0.9)))
