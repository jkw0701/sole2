"""The map that the policy reads agrees with the terrain and the label model."""

import math

import numpy as np
import pytest
import torch

from sole2 import maps, terrain
from sole2.heightgrid import HeightGrid
from sole2.labels import LabelModel, TerrainLabel
from sole2.maps import HEIGHT, ImitatedMap, MapReader, to_frame, to_world

LABEL = "outputs/labels/label_model.pt"


@pytest.fixture(scope="module")
def world():
    tiles = terrain.load(["stairs_up", "stones"], [6], [0])
    grid, model = HeightGrid.from_tiles(tiles), LabelModel.load(LABEL)
    return tiles, grid, model


def _poses(tiles, n=64):
    rng = torch.Generator("cuda").manual_seed(0)
    centre = torch.tensor(tiles.centres.reshape(-1, 2), device="cuda").float()
    xy = centre[torch.arange(n) % len(centre)] + torch.rand(n, 2, device="cuda", generator=rng)
    yaw = (torch.rand(n, 1, device="cuda", generator=rng) - 0.5) * 2 * math.pi
    return torch.cat([xy, yaw], -1)


def test_frames_are_inverse():
    pose, p = torch.randn(5, 3).cuda(), torch.randn(5, 7, 2).cuda()
    assert torch.allclose(to_frame(to_world(p, pose), pose), p, atol=1e-5)
    ahead = to_world(torch.tensor([[[1.0, 0.0]]]), torch.tensor([[2.0, 3.0, math.pi / 2]]))
    assert torch.allclose(ahead, torch.tensor([[[2.0, 4.0]]]), atol=1e-6)


def test_exact_map_reads_the_terrain_and_the_label(world):
    tiles, grid, model = world
    label = TerrainLabel(model, grid)
    scanner = ImitatedMap(grid, label.blurred, 64)
    scanner.noisy = False
    pose, ids = _poses(tiles), torch.arange(64).cuda()
    z_ref = torch.full((64,), 0.1).cuda()
    reader = MapReader(64, model, "cuda")
    reader.store(ids, *scanner.scan(ids, pose, z_ref), pose)
    cells = maps.cell_centres("cuda")[6:44, 6:26].reshape(-1, 2).expand(64, -1, -1)
    got, at = reader.read(cells), to_world(cells, pose)
    assert torch.allclose(got[:, HEIGHT], grid.sample(at, label.blurred) - 0.1, atol=1e-4)
    where = torch.cat([at, pose[:, None, 2:].expand(-1, at.shape[1], -1)], -1)
    want = torch.sigmoid(label(where, z_ref[:, None].expand(-1, at.shape[1])))
    error = (reader.hold(cells) - want).abs()
    # The map's 4 cm cells blur edges a little more than the terrain grid does.
    assert error.mean() < 0.03 and error.quantile(0.95) < 0.15


def test_imitated_errors_are_small_on_open_ground_and_larger_at_edges(world):
    tiles, grid, model = world
    label = TerrainLabel(model, grid)
    scanner = ImitatedMap(grid, label.blurred, 64)
    pose, ids = _poses(tiles), torch.arange(64).cuda()
    height, sigma, _ = scanner.scan(ids, pose, torch.zeros(64).cuda())
    points = scanner.centres.expand(64, -1, -1)
    true = grid.sample(to_world(points, pose), label.blurred).view_as(height)
    error = (height - true).abs()
    edge = (true - maps.smooth(true)).abs() > 0.03
    assert 0.005 < error[~edge].median() < 0.03
    assert error[edge].mean() > 2 * error[~edge].mean()
    assert sigma[edge].mean() > 2 * sigma[~edge].mean()
    assert np.isfinite(height.cpu().numpy()).all()


def test_imitated_errors_stay_at_their_place_on_the_ground(world):
    """Two maps from poses 5 cm apart err alike where they overlap; other robots err otherwise."""
    tiles, grid, model = world
    label = TerrainLabel(model, grid)
    scanner = ImitatedMap(grid, label.blurred, 64)
    ids, z_ref = torch.arange(64).cuda(), torch.zeros(64).cuda()
    pose = _poses(tiles, 1).expand(64, -1).clone()  # all at one place, as one robot after another
    cells = maps.cell_centres("cuda").view(-1, 2).expand(64, -1, -1)

    def errors(pose):
        height = scanner.scan(ids, pose, z_ref)[0]
        return height - grid.sample(to_world(cells, pose), label.blurred).view_as(height)

    def alike(a, b):
        return torch.corrcoef(torch.stack([a.flatten(), b.flatten()]).clamp(-0.5, 0.5))[0, 1]

    first = errors(pose)
    ahead = torch.stack([0.05 * torch.cos(pose[:, 2]), 0.05 * torch.sin(pose[:, 2])], -1)
    moved = pose + torch.cat([ahead, torch.zeros(64, 1).cuda()], -1)
    second = errors(moved)
    inner = cells[:, (cells[0, :, 0] > -0.5) & (cells[0, :, 0] < 1.2)]
    place = to_frame(to_world(inner, pose), moved)
    here, there = (
        maps.sample(first[:, None], inner)[:, 0],
        maps.sample(second[:, None], place)[:, 0],
    )
    assert alike(here, there) > 0.8
    assert alike(first, first.roll(1, 0)) < 0.5
    for _ in range(3 * maps.CHANGE):
        late = errors(pose)
    # What is left is the part that lasts a whole walk: the shift, turn and offset.
    assert alike(first, late) < 0.8


def test_humps_come_with_a_large_uncertainty_and_go(world):
    tiles, grid, model = world
    label = TerrainLabel(model, grid)
    ids, z_ref = torch.arange(64).cuda(), torch.zeros(64).cuda()
    pose = _poses(tiles, 1).expand(64, -1).clone()  # in front of the stairs, on level ground
    torch.manual_seed(0)
    scanner = ImitatedMap(grid, label.blurred, 64, humps=1.0)
    under = maps.cell_centres("cuda").norm(dim=-1) < 0.3
    true = grid.sample(to_world(scanner.centres.expand(64, -1, -1), pose), label.blurred)
    true = true.view(64, maps.NX, maps.NY)[:, under]
    height, sigma, _ = scanner.scan(ids, pose, z_ref)
    error = (height[:, under] - true).amax(1)
    now = scanner.hump[:, 4] <= scanner.age
    assert 0.25 < now.float().mean() < 0.75
    assert error[now].median() > 0.15 and error[~now].median() < 0.1
    assert sigma[:, under].amax(1)[now].median() > 0.1
    for _ in range(170):
        height, *_ = scanner.scan(ids, pose, z_ref)
    assert (height[:, under] - true).amax(1).median() < 0.1
