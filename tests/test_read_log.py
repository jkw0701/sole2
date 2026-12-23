"""The log reader finds out how wrong the robot's attitude sensor and joint zeros are."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from sole2.deploy import robot_constants

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy"))
import read_log as log  # noqa: E402


@pytest.fixture(scope="module")
def robot():
    return robot_constants()


def _standing(robot: dict, seconds: float = 4.0, yaw: float = 0.7) -> np.ndarray:
    """A robot that stands with level soles and turned by ``yaw``."""
    s = np.zeros(round(50 * seconds), log.STEPS)
    s["time"], s["mode"], s["loads"] = 0.02 * np.arange(len(s)), log.WALK, 170.0
    s["q"] = robot["default_pos"]
    s["quat"] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    s["moved"][:, 2] = 0.2  # counts turns from another start than the IMU
    return s


def _pitched(steps: np.ndarray, deg: float) -> np.ndarray:
    """The same with an attitude sensor that believes the robot leans ahead by ``deg``."""
    out, (w, _, _, z) = steps.copy(), steps["quat"][0]
    c, d = math.cos(math.radians(deg) / 2), math.sin(math.radians(deg) / 2)
    out["quat"] = [w * c, -z * d, w * d, z * c]
    return out


def test_a_wrong_attitude_sensor_makes_both_soles_seem_to_lean(robot):
    level = _standing(robot)
    wrong = log.leans(_pitched(level, 2.0), robot) - log.leans(level, robot)
    assert np.allclose(wrong, [[2, 0], [2, 0]], atol=0.02)


def test_a_wrong_joint_zero_makes_one_sole_seem_to_lean(robot):
    level = _standing(robot)
    other = level.copy()
    ankle = robot["joints"].index("right_ankle_pitch_joint")
    other["q"][:, ankle] += math.radians(1.5)
    wrong = log.leans(other, robot) - log.leans(level, robot)
    assert np.allclose(wrong, [[0, 0], [1.5, 0]], atol=0.02)


def test_the_summary_tells_how_far_a_standing_robot_moved(robot):
    steps = _standing(robot)
    steps["moved"][:, 0] = np.linspace(0, 0.3, len(steps))
    steps["loads"][:20] = 0.0  # still on the crane
    maps = np.zeros(0, log.MAPS)
    assert "stood   3.6 s and moved 0.27 m" in log.summary(steps, maps, robot)
    steps["loads"][30:, 0] = 340.0 * (np.arange(len(steps) - 30) // 20 % 2)
    steps["loads"][30:, 1] = 340.0 - steps["loads"][30:, 0]  # it steps all the time
    assert "stood   3.6 s and moved 0.27 m" in log.summary(steps, maps, robot)
    steps["command"][:, 0] = 0.5
    assert "stood" not in log.summary(steps, maps, robot)
