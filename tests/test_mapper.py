"""The robot's map maker counts the points as the simulated sensors of training do."""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from sole2 import terrain
from sole2.deploy import robot_constants
from sole2.encoder import Encoder, grid_centres
from sole2.heightgrid import HeightGrid
from sole2.sensors import MARGIN, RAYS, Poses, Sensors, body_capsules

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy"))
import mapper as robot_code  # noqa: E402
from mapper import Mapper, State, matrix, pick_depth, quaternion  # noqa: E402


@pytest.fixture(scope="module")
def mapper(tmp_path_factory):
    from sole2.deploy import export_encoder

    folder = tmp_path_factory.mktemp("robot")
    Encoder().save(folder / "encoder.pt")
    export_encoder(folder / "encoder.pt", folder)
    (folder / "robot.json").write_text(json.dumps(robot_constants()))
    return Mapper(folder)


def _nlerp(a, b, f):
    q = (1 - f)[:, None] * a + f[:, None] * b * np.sign(a @ b)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _rotate(q, v, back=False):
    u = -q[:, 1:] if back else q[:, 1:]
    t = 2 * np.cross(u, v)
    return v + q[:, :1] * t + np.cross(u, t)


def test_a_moving_robot_counts_the_same_points_as_in_training(mapper):
    from sole2.robot import robot_cfg

    torch.manual_seed(0)
    tiles = terrain.load(["stairs_up"], [5], (0,))
    grid = HeightGrid.from_tiles(tiles)
    model = robot_cfg().build().spec.compile()
    data = [mujoco.MjData(model) for _ in range(2)]
    x, y = tiles.centres[0, 0]
    rng, states = np.random.default_rng(0), []
    for k, d in enumerate(data):
        d.qpos[:] = model.key_qpos[0]
        # The pelvis turns, leans and bends its waist during the sweep, but stays in its place.
        d.qpos[:3] = [
            x,
            y,
            float(grid.sample(torch.tensor([[x, y]], device="cuda").float())[0]) + 0.76,
        ]
        mujoco.mju_euler2Quat(
            d.qpos[3:7], np.array([0.03 * k, 0.05 + 0.04 * k, 0.8 + 0.1 * k]), "xyz"
        )
        d.qpos[7:] += 0.1 * k * rng.normal(size=29)
        mujoco.mj_kinematics(model, d)
        states.append(
            State(0.1 * k, d.qpos[3:7].copy(), d.qpos[7:].copy(), np.array([0, 0, 0.1 * k, 0]))
        )
    gpu = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda")[None]  # noqa: E731
    names, a, b, r = body_capsules(model)
    torso, end = model.body("torso_link").id, data[1]
    ids = [model.body(n).id for n in names]
    rot = end.xmat[ids].reshape(-1, 3, 3)
    ends = [end.xpos[ids] + np.einsum("cij,cj->ci", rot, e) for e in (a, b)]
    poses = [np.r_[d.xpos[torso], d.xquat[torso]] for d in data]
    yaw = math.atan2(end.xmat[1].reshape(3, 3)[1, 0], end.xmat[1].reshape(3, 3)[0, 0])
    at = Poses(
        gpu(poses[0]),
        gpu(poses[1]),
        gpu(end.xpos[1]),
        gpu(yaw),
        gpu(ends[0]),
        gpu(ends[1]),
        torch.tensor(r, device="cuda"),
    )
    sensors = Sensors(grid, 1, 0.76, noisy=False)
    counts, cloud, flash = sensors.render(
        torch.zeros(1, dtype=torch.long, device="cuda"), at, points=True
    )
    counts, cloud, flash = (v[0].double().cpu().numpy() for v in (counts, cloud, flash))

    # Back from the level frame to what each sensor itself measured.
    def raw(p, quat, mount):
        seen = (p != 0).any(1)
        p = p - [0, 0, 0.76]
        c, s = math.cos(yaw), math.sin(yaw)
        p = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) - (end.xpos[torso] - end.xpos[1])
        return np.where(seen[:, None], (_rotate(quat, p, back=True) - mount[1]) @ mount[0], 0.0)

    f = np.arange(RAYS) / RAYS
    points = raw(cloud, _nlerp(poses[0][3:], poses[1][3:], f), mapper.lidar)
    z = raw(flash, np.repeat(poses[1][None, 3:], len(flash), 0), mapper.camera)[:, 0]
    mapper.reset()
    for state in states:
        mapper.feel(state)
    mine = mapper.voxels(0.1, points, 0.1 * f, z.reshape(40, 64), 0.1)
    assert counts.sum() > 5000
    # Ground within 3 cm of the feet and shins is taken for the body, the rest agrees but for
    # rounding.
    assert -5 <= counts.sum() - mine.sum() < 0.03 * counts.sum()
    x, y = grid_centres().numpy().transpose(2, 0, 1)
    far = (x < -0.4) | (x > 0.6) | (np.abs(y) > 0.48)
    assert np.abs(counts - mine)[:, far].sum() < 0.005 * counts.sum()


def test_points_on_the_own_body_are_dropped(mapper):
    mapper.reset()
    q0 = np.array(mapper.robot["default_pos"])
    mapper.feel(State(0.0, np.array([1.0, 0, 0, 0]), q0, np.zeros(4)))
    rot, pos = mapper.place(q0)
    # Points on the surface of every capsule, seen from the LiDAR.
    ends = (
        np.einsum("cij,cej->cei", rot[mapper.cap_body], mapper.cap_ends)
        + pos[mapper.cap_body][:, None]
    )
    side = np.array([0.0, 1.0, 0.0]) * (mapper.cap_radius[:, None] + 0.005)
    body = np.concatenate([ends.mean(1) + side, ends.mean(1) - side])
    ground = np.array([[0.8, 0.1, -0.76], [0.4, -0.5, -0.76]])
    points = (np.concatenate([body, ground]) - pos[mapper.torso]) @ rot[mapper.torso]
    cloud = (points - mapper.lidar[1]) @ mapper.lidar[0]
    counts = mapper.voxels(0.0, cloud, np.zeros(len(cloud)), np.zeros((40, 64)), 0.0)
    assert counts.sum() == 2


def test_no_ray_that_hits_the_real_shape_of_the_robot_is_taken_for_ground(mapper):
    from sole2 import mjrobot

    tiles = terrain.load(["flat"], [1], (0,))
    grid = HeightGrid.from_tiles(tiles, "cpu")
    centre = tiles.centres[0, 0]
    model = mjrobot.build(mjrobot.tile_heights(tiles, 0, 0), centre)
    data, rng = mujoco.MjData(model), np.random.default_rng(0)
    eyes = mjrobot.Eyes(model, grid, mapper.robot, rng)
    q0 = np.array(mapper.robot["default_pos"])
    hits = {"lidar_mount": 0, "camera_mount": 0}
    for _ in range(30):
        q = q0 + rng.uniform(-0.3, 0.3, 29)
        data.qpos[:3] = [centre[0], centre[1], float(grid.heights.max()) + 0.85]
        data.qpos[3:7], data.qpos[7:] = [1, 0, 0, 0], q
        mujoco.mj_kinematics(model, data)
        mapper.reset()
        mapper.feel(State(0.0, np.array([1.0, 0, 0, 0]), q, np.zeros(4)))
        for mount, (rot, pos) in (("lidar_mount", mapper.lidar), ("camera_mount", mapper.camera)):
            rays = (
                eyes.rays
                if mount == "camera_mount"
                else eyes.pattern[rng.integers(790_000) :][:6000]
            )
            far, own = eyes.cast(data, mount, rays)
            dropped = mapper._own((rays * far[:, None]) @ rot.T + pos, 0.0)
            own &= far > (0.28 if mount == "camera_mount" else 0.0)  # nearer is out of its range
            assert dropped[own].all()
            assert dropped[~own & (far > 0)].mean() < 0.01
            hits[mount] += own.sum()
    assert min(hits.values()) > 500


def test_the_depth_image_is_read_along_the_trained_rays(mapper):
    h, w = 480, 848
    fx = 425.0  # what a D435i reports at this size
    v, u = np.mgrid[:h, :w]
    image = 1.0 + 0.001 * u + 0.0005 * v
    z = pick_depth(image, fx, fx, 0.5 * w - 0.5, 0.5 * h - 0.5, mapper.robot)
    assert z.shape == (40, 64)
    assert np.all(np.diff(z, axis=1) > 0) and np.all(np.diff(z, axis=0) > 0)
    # The middle of the four central rays is the middle of the image.
    assert z[19:21, 31:33].mean() == pytest.approx(image.mean(), abs=1e-3)


def test_quaternions_survive_the_way_through_matrices():
    rng = np.random.default_rng(0)
    for q in rng.normal(size=(50, 4)):
        q /= np.linalg.norm(q)
        assert abs(quaternion(matrix(q)) @ q) == pytest.approx(1.0, abs=1e-9)


def test_the_robot_removes_points_on_its_body_as_in_training():
    """Another margin on the robot would show the policy humps, or gaps, that it never saw."""
    assert robot_code.MARGIN == MARGIN
