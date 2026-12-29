"""The robot's C++ controller computes the same as the Python control loop.

Needs the program ``replay``: cmake --build outputs/controller_build --target replay
"""

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sole2.deploy import Controller, follow

REPLAY = Path(__file__).parents[1] / "outputs" / "controller_build" / "replay"


@pytest.mark.skipif(not REPLAY.exists(), reason="build deploy/controller first")
def test_both_control_loops_answer_the_same_inputs_alike(either_folder, tmp_path):
    folder = either_folder
    robot, rng = Controller(folder / "robot"), np.random.default_rng(0)
    rate, phase = rng.uniform(0.3, 1.5, 29), rng.uniform(0, 2 * np.pi, 29)
    inputs, wanted, shifts = [], [], []
    for k in range(150):
        t = 0.02 * k
        q = robot.q0 + 0.25 * np.sin(2 * np.pi * rate * t + phase)
        dq = 0.25 * 2 * np.pi * rate * np.cos(2 * np.pi * rate * t + phase)
        # The feet carry in turns, with both in the air for a moment; the heading passes pi.
        roll, pitch, yaw = 0.1 * math.sin(3 * t), 0.15 * math.sin(2 * t), 2.6 + 0.5 * t
        c, s = np.cos([roll / 2, pitch / 2, yaw / 2]), np.sin([roll / 2, pitch / 2, yaw / 2])
        quat = np.array(
            [c[0] * c[1] * c[2] + s[0] * s[1] * s[2], s[0] * c[1] * c[2] - c[0] * s[1] * s[2],
             c[0] * s[1] * c[2] + s[0] * c[1] * s[2], c[0] * c[1] * s[2] - s[0] * s[1] * c[2]]
        )  # fmt: skip
        tau = rng.normal(0, 1, 29)
        for f, links in enumerate(robot.robot["legs"]):
            turn, at, axes, anchors = follow(links, q)
            sole = at + turn @ np.mean(robot.robot["sole_corners"], 0)
            force = np.array([10.0, 5.0, 350 * math.sin(2 * np.pi * 0.8 * t + math.pi * f)])
            for link, axis, anchor in zip(links, axes, anchors, strict=True):
                tau[link["joint"]] -= np.cross(axis, sole - anchor) @ np.maximum(force, 0)
        gyro, command, age = rng.normal(0, 1, 3), rng.uniform(-1, 1, 3), rng.uniform(0.02, 0.16)
        command *= not 40 <= k < 130  # told to stand, though its legs move on
        new = k % 5 == 0
        row = [quat, gyro, q, dq, tau, command, [age, new]]
        if new:
            robot.map = rng.uniform(-0.5, 0.5, robot.map.shape).astype(np.float32)
            row.append(robot.map.ravel())
        for _ in range(10):
            accel = np.append(rng.normal(0, 2, 3) + [0, 0, 9.81], quat).astype(np.float32)
            row.append(accel)
            robot.push(accel[:3], accel[3:], 0.002)
        inputs.append(np.concatenate(row).astype(np.float32))
        quat, gyro, q, dq, tau, command = (np.asarray(v, dtype=np.float32) for v in row[:6])
        robot.feel(gyro, quat, q, tau)
        target = robot.act(gyro, quat, q, dq, command, float(np.float32(age)))
        shifts.append(np.abs(robot.anchor.shift).max())
        wanted.append(
            np.concatenate([target, robot.odometry.moved, robot.loads, robot.lookups.ravel()])
        )
    np.concatenate(inputs).tofile(tmp_path / "in")
    subprocess.run([REPLAY, folder / "robot", tmp_path / "in", tmp_path / "out"], check=True)
    got, wanted = np.fromfile(tmp_path / "out", np.float32).reshape(150, -1), np.array(wanted)
    loads = wanted[:, 33:35]
    assert loads.max() > 200 and (loads.max(1) < 50).any()
    assert max(shifts[:40]) == 0 and max(shifts) > 0.005 and shifts[-1] < 0.5 * max(shifts)
    assert np.abs(wanted[-1, 29:32]).min() > 0.02  # the legs have moved the robot
    assert np.allclose(got[:, :29], wanted[:, :29], atol=1e-3)
    assert np.allclose(got[:, 29:33], wanted[:, 29:33], atol=1e-4)
    assert np.allclose(got[:, 33:35], loads, atol=0.05)
    assert np.allclose(got[:, 35:], wanted[:, 35:], atol=1e-3)
