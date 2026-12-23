"""The simulated sensors, the rig that carries them and the encoder agree on all frames."""

import pytest
import torch

from sole2 import terrain
from sole2.encoder import Encoder, grid_centres, look_up
from sole2.heightgrid import HeightGrid
from sole2.labels import LabelModel, TerrainLabel
from sole2.maps import to_world
from sole2.rig import SWEEPS, Rig
from sole2.sensors import RAYS, Sensors

N = 16


@pytest.fixture(scope="module")
def rig():
    torch.manual_seed(0)
    tiles = terrain.load(["stairs_up", "stones", "climb_up"], [6], [0])
    grid = HeightGrid.from_tiles(tiles)
    label = TerrainLabel(LabelModel.load("outputs/labels/label_model.pt"), grid)
    return Rig(label, torch.tensor(tiles.centres.reshape(-1, 2), device="cuda").float(), N)


def _errors(rig, sensors, k):
    """Height of every seen point minus the terrain's height at the same place."""
    _, cloud, flash = sensors.render(torch.arange(N, device="cuda"), rig.poses(k), points=True)
    pose, zero = rig.frame(k)
    p = torch.cat([cloud, flash], 1)
    error = p[..., 2] - (rig.grid.sample(to_world(p[..., :2], pose)) - zero[:, None])
    seen = p.abs().sum(-1) > 0
    return error[:, :RAYS][seen[:, :RAYS]], error[:, RAYS:][seen[:, RAYS:]]


def test_exact_sensors_see_the_terrain_where_the_frame_says(rig):
    sensors = Sensors(rig.grid, N, 0.76, noisy=False)
    rig.draw(moving=False)
    for k in (1, 10, SWEEPS):
        lidar, depth = _errors(rig, sensors, k)
        assert len(lidar) > 2000 * N and len(depth) > 1000 * N
        # Points on vertical faces may land on either side of the edge.
        assert lidar.abs().quantile(0.9) < 0.004
        assert depth.abs().quantile(0.9) < 0.004


def test_motion_within_a_sweep_smears_the_points(rig):
    sensors = Sensors(rig.grid, N, 0.76, noisy=False)
    rig.draw(moving=True)
    moving, _ = _errors(rig, sensors, SWEEPS)
    rig.moving = False
    still, _ = _errors(rig, sensors, SWEEPS)
    # Up to 12 cm of travel moves points across edges but hardly matters on level ground.
    assert (moving.abs() > 0.02).float().mean() > 2 * (still.abs() > 0.02).float().mean()
    assert moving.abs().median() < 0.02


def test_walks_go_where_they_are_sent_and_keep_going(rig):
    rig.draw(way=torch.pi / 2)
    step = torch.stack([rig.motion(k) for k in range(1, SWEEPS + 1)]).sum(0)
    assert (step[:, 1] > 0.2).all() and (step[:, 0].abs() < 0.5 * step[:, 1]).all()
    rig.draw(aside=1.0)
    course = rig.course.clone()
    assert (course.abs() > 0.26).all() and (course > 0).any() and (course < 0).any()
    rig.draw(onward=torch.ones(N, dtype=torch.bool, device="cuda"), aside=1.0)
    assert (rig.course == course).sum() > N / 2
    rig.draw()
    assert rig.course.isnan().all()


def test_warp_by_the_true_motion_carries_the_map_along(rig):
    rig.draw()
    encoder = Encoder().cuda()
    centres = grid_centres("cuda")
    inside = ((centres[..., 0] - 0.6).abs() < 1.3) & (centres[..., 1].abs() < 1.3)
    for k in (2, 11, SWEEPS):
        motion = rig.motion(k)
        old = rig.heights(k - 1)[:, None].expand(-1, 32, -1, -1)
        carried = encoder.warp(old, motion)[:, 0] - motion[:, 3, None, None]
        error = (carried - rig.heights(k))[:, inside].abs()
        assert error.median() < 0.002
        assert error.mean() < 0.02  # interpolation errors at edges
        still = (old[:, 0] - rig.heights(k))[:, inside].abs().mean()
        assert still > 2 * error.mean()


def test_label_at_random_soles_matches_the_heights_it_is_read_from(rig):
    rig.draw()
    points = torch.rand(N, 64, 2, device="cuda") - 0.5
    yaw = torch.zeros(N, 64, device="cuda")
    touchdown = rig.label.model.nominal.expand(N, 64, 5)
    hold = rig.affordance(9, points, yaw, touchdown)
    pose, zero = rig.frame(9)
    where = torch.cat([to_world(points, pose), pose[:, None, 2:].expand(-1, 64, -1)], -1)
    want = torch.sigmoid(rig.label(where, zero[:, None].expand(-1, 64)))
    assert torch.allclose(hold, want, atol=1e-5)
    assert look_up(rig.heights(9)[:, None], points).shape == (N, 1, 64)


def test_the_rig_starts_on_ground_and_never_dives_into_holes(rig):
    for _ in range(4):
        rig.draw()
        level = rig.pelvis[..., 2]
        assert torch.isfinite(level).all()
        assert (level[:, 1:] - level[:, :-1]).abs().max() < 0.45


def test_walks_go_on_where_they_ended_and_can_stand(rig):
    torch.manual_seed(1)
    rig.draw()
    end, yaw = rig.pelvis[:, -1].clone(), rig.yaw[:, -1].clone()
    n = rig.n
    onward = torch.arange(n, device="cuda") % 2 == 0
    rest = torch.arange(n, device="cuda") % 4 < 2
    rig.draw(onward=onward, rest=rest)
    assert torch.equal(rig.pelvis[onward, 0], end[onward])
    assert torch.allclose(rig.yaw[onward, 0], yaw[onward], atol=1e-5)
    assert (rig.pelvis[~onward, 0] - end[~onward]).norm(dim=-1).min() > 0.1
    steps = (rig.pelvis[:, 2:] - rig.pelvis[:, 1:-1]).norm(dim=-1).amax(1)
    assert steps[rest].max() < 1e-4 and steps[~rest].median() > 0.02
    # The first sweep takes up the change of the stance height, no more than one step's.
    assert (rig.pelvis[onward, 1, 2] - end[onward, 2]).abs().max() < 0.7
    assert (rig.posture[rest] == rig.posture[rest, :1]).all()
    held = rig.posture[onward & rest, -1].clone()
    rig.draw(onward=torch.ones_like(onward), rest=torch.ones_like(rest))
    assert torch.equal(rig.posture[onward & rest, 0], held)
    still = rig.poses(0)
    assert torch.equal(still.torso, still.torso_start)
