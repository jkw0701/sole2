"""The films of walks show what the robot saw, the right way round."""

import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from sole2 import terrain
from sole2.deploy import robot_constants
from sole2.heightgrid import HeightGrid
from sole2.maps import NX, NY
from sole2.mjrobot import SWEEP_EVERY, Eyes, build

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import film  # noqa: E402

TURNED = 2.0
"""Where the robot faces in the world (rad)."""
BOX = 1.4 * np.array([np.cos(TURNED), np.sin(TURNED)])
"""Middle of a box in front of it, 0.6 m wide and 0.4 m high."""


@pytest.fixture(scope="module")
def clip() -> dict:
    """A robot that stands before a box for 0.2 s. Its map: a foot would hold on its left only."""
    edge = -(terrain.N // 2) * terrain.CELL
    x = edge + terrain.CELL * np.arange(terrain.N)
    inside = (np.abs(x[:, None] - BOX[0]) < 0.3) & (np.abs(x[None] - BOX[1]) < 0.3)
    heights = np.where(inside, 0.4, 0.0).astype(np.float32)
    model = build(heights, np.zeros(2))
    eyes = Eyes(model, HeightGrid(torch.from_numpy(heights), edge, edge), robot_constants())
    data, notes = mujoco.MjData(model), film.Notes()
    data.qpos[:] = model.key_qpos[0]
    data.qpos[3:7] = np.cos(TURNED / 2), 0, 0, np.sin(TURNED / 2)
    mujoco.mj_forward(model, data)
    seen = np.zeros((1, 4, NX, NY), dtype=np.float32)
    seen[0, 3, :, NY // 2 :] = 1.0
    seen[0, 0, 45:55, 5:12] = 0.4
    robot = SimpleNamespace(map=seen, lookups=np.array([[0.3, 0.1], [0.3, -0.1], [0.6, 0.1], [0.6, -0.1]]))  # fmt: skip
    for k in range(100):
        eyes.step(data, k)
        notes.add(k, data, eyes, robot, 0, eyes.depth(data))
        if k % SWEEP_EVERY == 0:
            eyes.sweep()
    return {
        "frames": notes.frames, "points": notes.points, "heights": heights, "centre": np.zeros(2),
        "facing": np.degrees(TURNED), "asked": (0.5, 0.0, 0.0), "title": "test", "end": "done",
    }  # fmt: skip


def test_a_film_has_a_picture_for_every_moment(clip, tmp_path, monkeypatch):
    film.film(str(tmp_path / "out.mp4"), [clip])
    assert (tmp_path / "out.mp4").stat().st_size > 1000
    assert len(clip["frames"]) == 5
    drawn = []
    monkeypatch.setattr(film, "write", lambda path, pictures: drawn.append(pictures.shape))
    film.film("", [clip, clip], sensors=True)
    film.film("", [clip, clip])
    assert drawn[0] == (2 * (5 + film.FPS), film.TALL, film.WIDE, 3)  # one after the other
    assert drawn[1] == (5 + 1 + film.FPS, film.H, 3 * film.W, 3)  # side by side


def test_the_map_is_not_mirrored(clip):
    """Seen from behind the robot, what is on its left is on the left of the picture."""
    picture = film._maps(clip)[0].astype(int)
    red, green = (
        np.argwhere((picture[..., a] > 100) & (picture[..., a] - picture[..., b] > 60))[:, 1]
        for a, b in ((0, 1), (1, 0))
    )
    assert len(red) > 5000
    assert len(green) > 5000
    assert green.mean() + 50 < red.mean()


def test_lidar_points_lie_where_they_were_measured(clip):
    points = np.concatenate(clip["points"])
    ground = points[film._on_ground(clip, points)]
    assert len(ground) < len(points)  # those on the robot's own body are left out
    high = ground[ground[:, 2] > 0.3]
    assert len(high) > 50
    assert np.abs(high[:, :2] - BOX).max() < 0.4  # its half width and the noise
    assert np.abs(high[:, 2] - 0.4).max() < 0.12
