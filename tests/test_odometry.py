"""The pelvis' motion from the legs and the accelerometer."""

import math

import numpy as np
import pytest
import torch

from sole2.odometry import CORNERS, Odometry, OdometryNoise

IMU = np.array([0.045, 0.0, -0.083])
SOLE = np.array(CORNERS)
H = 0.002


def _rot(yaw, pitch=0.0):
    c, s, a, b = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ [[a, 0, b], [0, 1, 0], [-b, 0, a]]


def _follow(pose, feet, loads, ticks, bias=(0.0, 0.0, 0.0)) -> np.ndarray:
    """What the filter says after ``ticks`` steps of 20 ms.

    ``pose(t)`` gives position and rotation of the pelvis, ``feet(k)`` the corners (2, 4, 3)
    in the world and ``loads(k)`` the loads at tick ``k``.
    """
    robot = Odometry(IMU)
    for k in range(ticks + 1):
        for i in range(10 if k else 0):
            t = 0.02 * (k - 1) + H * (i + 0.5)
            way = [p + r @ IMU for p, r in (pose(t - H), pose(t), pose(t + H))]
            lift = (way[0] - 2 * way[1] + way[2]) / H**2 + [0, 0, 9.81]
            rot = pose(t)[1]
            robot.push(rot.T @ lift + bias, rot, H)
        at, rot = pose(0.02 * k)
        spin = rot.T @ (pose(0.02 * k + H)[1] - pose(0.02 * k - H)[1]) / (2 * H)
        gyro = np.array([spin[2, 1], spin[0, 2], spin[1, 0]])
        robot.update(feet(k) - at, np.array(loads(k)), gyro, rot)
    return robot.moved


def test_walking_on_feet_that_stand_gives_the_motion():
    ground = np.stack([SOLE + [0.1, 0.1, 0.0], SOLE + [0.4, -0.1, 0.15]])

    def pose(t):  # from rest to 0.6 m/s
        s = t - 0.1 * (1 - math.exp(-t / 0.1))
        sway = 0.02 * math.sin(2 * math.pi * s)
        return np.array([0.6 * s, 0.1 * s + sway, 0.7 + 0.1 * s]), _rot(
            0.3 + 0.5 * s, 0.1 * math.sin(4 * s)
        )

    def feet(k):  # first the left foot stands and the right one swings, then the other way round
        at = ground.copy()
        at[1 if k <= 20 else 0] += [0.02 * k, 0.0, 0.05]
        return at

    moved = _follow(pose, feet, lambda k: (300, 0) if k <= 20 else (0, 300), 40)
    way = _rot(0.3).T @ (pose(0.8)[0] - pose(0.0)[0])
    assert np.allclose(moved, [way[0], way[1], 0.35, 0.07], atol=6e-3)


def test_a_foot_that_rolls_over_its_toe_is_not_motion():
    toe = np.array([SOLE[:, 0].max(), 0.0, SOLE[0, 2]])

    def feet(k):
        rolled = (SOLE - toe) @ _rot(0.0, 0.03 * k).T + toe - [0, 0, 0.7]
        return np.stack([rolled, rolled])

    assert np.linalg.norm((feet(20) - feet(0)).mean((0, 1))) > 0.05
    still = lambda t: (np.zeros(3), np.eye(3))  # noqa: E731
    assert np.abs(_follow(still, feet, lambda k: (300, 0), 20)).max() < 2e-3


def test_in_the_air_the_accelerometer_goes_on():
    def pose(t):  # speeds up to 0.8 m/s in 0.2 s, then the ground is gone
        s, u = min(t, 0.2), max(t - 0.2, 0.0)
        return np.array([2 * s * s + 0.8 * u, 0.0, 0.7 - 0.5 * 9.81 * u * u]), np.eye(3)

    def feet(k):  # what the feet do in the air does not matter
        return np.stack([SOLE, SOLE]) + 0.1 * max(k - 10, 0)

    moved = _follow(pose, feet, lambda k: (300, 300) if k <= 10 else (0, 0), 16)
    assert np.allclose(moved, [0.176, 0, 0, pose(0.32)[0][2] - 0.7], atol=0.015)


def test_a_loaded_foot_that_slides_is_not_motion():
    still = lambda t: (np.zeros(3), np.eye(3))  # noqa: E731
    slides = lambda k: np.stack([SOLE, SOLE]) + [0.016 * k, 0.0, 0.0]  # noqa: E731
    moved = _follow(still, slides, lambda k: (300, 0), 10)
    assert np.abs(moved).max() < 0.02  # the foot slid 0.16 m


def test_while_standing_a_wrong_accelerometer_does_little():
    still = lambda t: (np.zeros(3), np.eye(3))  # noqa: E731
    stands = lambda k: np.stack([SOLE, SOLE])  # noqa: E731
    moved = _follow(still, stands, lambda k: (170, 170), 100, bias=(0.2, 0.0, 0.1))
    assert np.abs(moved).max() < 0.02


def test_noise_keeps_the_motion_on_average():
    torch.manual_seed(0)
    true = torch.tensor([0.07, 0.01, 0.05, 0.0], device="cuda").expand(20000, 4)
    noise = OdometryNoise(20000)
    noisy = noise(true)
    assert float(noisy[:, 0].mean()) == pytest.approx(0.985 * 0.07, abs=5e-4)
    assert torch.allclose(noisy[:, 2:].mean(0), true[0, 2:], atol=5e-4)
    ids = torch.tensor([3, 5], device="cuda")
    steady = torch.stack([noise(true[:2], ids) for _ in range(4000)]).mean(0)
    assert torch.allclose(steady, true[:2] * torch.cat(
        [noise.gain[ids].expand(2, 2), torch.ones(2, 2, device="cuda")], 1
    ) + noise.drift[ids], atol=5e-4)  # fmt: skip
