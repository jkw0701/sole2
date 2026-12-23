"""Motion of the pelvis from the legs and the IMU, and its errors for training the encoder.

The robot and the simulation tests use ``Odometry``. The training simulators know the true
motion; ``OdometryNoise`` gives it the errors that ``Odometry`` makes.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from sole2.contact import SOLE_POINTS

CORNERS = tuple(
    (float(x), float(y), float(SOLE_POINTS[:, 2].min()))
    for x in (SOLE_POINTS[:, 0].min(), SOLE_POINTS[:, 0].max())
    for y in (SOLE_POINTS[:, 1].min(), SOLE_POINTS[:, 1].max())
)
"""Corners of the sole in the frame of the ankle roll link."""
CARRIES = 50.0
"""A foot counts as standing from this load (N) on."""
GRAVITY = np.array([0.0, 0.0, 9.81])

FULL_LOAD = 250.0
"""From this load (N) on, a foot is trusted fully; an unloaded one counts next to nothing."""
SHAKES = 0.02
"""Uncertainty (m/s) that the accelerometer adds to the velocity in a tick."""
CREEPS = 0.05
"""Uncertainty (m/s) of the velocity that a loaded foot tells."""
SLIPS = 0.15
"""A foot that disagrees by more than this (m/s) moves itself and is not trusted."""
LEARNS = 0.02
"""Share of the accelerometer's steady error that is learned per tick, in about a second."""


class Odometry:
    """A filter of the pelvis' velocity, 50 times a second.

    The accelerometer says how the velocity changes and the feet that stand say what it is.
    ``push`` takes every message of the IMU, ``update`` once per control step the corners of
    the soles and the loads of the feet. deploy/controller/brain.hpp does the same in C++.
    """

    def __init__(self, imu: np.ndarray):
        self.imu = np.asarray(imu, dtype=float)  # where the IMU sits in the pelvis' frame
        self.reset()

    def reset(self) -> None:
        self.moved = np.zeros(4)  # x and y in the first heading frame, turn, rise
        self.velocity, self.variance = np.zeros(3), 0.01
        self.pull = np.zeros(3)  # steady error of the accelerometer in the pelvis' frame (m/s2)
        self.corners: np.ndarray | None = None
        self._start_tick()

    def _start_tick(self) -> None:
        self.gain, self.way, self.span = np.zeros(3), np.zeros(3), 0.0

    def push(self, accel: np.ndarray, rot: np.ndarray, dt: float) -> None:
        """One reading of the accelerometer (m/s2, 9.81 upwards at rest) that holds for ``dt``."""
        change = (rot @ accel - GRAVITY) * dt
        self.way += (self.gain + 0.5 * change) * dt
        self.gain += change
        self.span += dt

    def update(self, corners: np.ndarray, loads: np.ndarray, gyro, rot: np.ndarray) -> None:
        """One tick: sole corners (2, 4, 3) from the pelvis, along the axes of the world."""
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        arm, swing = rot @ self.imu, rot @ np.cross(gyro, self.imu)
        if self.corners is None:
            self.first_yaw = yaw
        elif self.span > 0:
            # Mean velocity over the tick by the accelerometer; the IMU swings about the pelvis.
            pull = rot @ self.pull * self.span
            mean = self.velocity + self.swing + (self.way - (arm - self.arm)) / self.span
            mean = mean - 0.5 * pull
            self.variance += SHAKES**2
            seen = (self.corners - corners) / self.span
            height = 0.5 * (self.corners + corners)[..., 2]
            loads_held = np.minimum(self.loads, loads)
            fix = np.zeros(3)
            for f in np.argsort(-loads_held, kind="stable"):
                # A foot rolls over its heel and its toe: the corner at rest is low and moves
                # as little as the accelerometer allows.
                off = np.linalg.norm(seen[f] - mean - fix, axis=-1)
                cost = np.minimum((height[f] - height[f].min()) / 0.012, 6.0) + off / 0.05
                rests = np.exp(cost.min() - cost)
                error = rests @ seen[f] / rests.sum() - mean - fix
                trust = min(max(loads_held[f] / FULL_LOAD, 0.02), 1.0)
                doubt = (CREEPS / trust) ** 2 * (1 + (error @ error / SLIPS**2) ** 2)
                share = self.variance / (self.variance + doubt)
                fix += share * error
                self.variance *= 1 - share
            step = (mean + fix) * self.span
            self.velocity = self.velocity + self.gain - pull - (swing - self.swing) + fix
            self.pull = np.clip(self.pull - LEARNS * (rot.T @ fix) / self.span, -0.5, 0.5)
            c, s = math.cos(self.first_yaw), math.sin(self.first_yaw)
            turn = math.remainder(yaw - self.yaw, 2 * math.pi)
            self.moved += [c * step[0] + s * step[1], c * step[1] - s * step[0], turn, step[2]]
        self.corners, self.loads, self.yaw = corners.copy(), np.array(loads), yaw
        self.arm, self.swing = arm, swing
        self._start_tick()


class OdometryNoise:
    """The true motion between sweeps with the errors that ``Odometry`` makes, or worse.

    On the simulated robot (ordinary MuJoCo, hard floor, 0.7 m/s) it finds 98 to 99.7% of the
    way; the rest is 1 to 3 mm per sweep along the ground and 1 to 8 mm in height. The noise
    here is about twice as large, for a real robot's joints and floors.
    """

    def __init__(self, walks: int, device: str | torch.device = "cuda"):
        self.gain = torch.ones(walks, 1, device=device)
        self.drift = torch.zeros(walks, 4, device=device)
        self.size = torch.tensor([0.0025, 0.0025, 0.004, 0.005], device=device)
        self.reset(torch.arange(walks, device=device))

    def reset(self, ids: torch.Tensor) -> None:
        """Other errors that stay the same during a walk."""
        u = 2 * torch.rand(len(ids), 5, device=ids.device) - 1
        self.gain[ids] = 0.985 + 0.03 * u[:, :1]
        self.drift[ids] = u[:, 1:] * u.new_tensor([0.0015, 0.0015, 0.002, 0.003])

    def __call__(self, motion: torch.Tensor, ids: torch.Tensor | slice = slice(None)):
        """Motions (n, [dx, dy, turn, rise]) as the robots ``ids`` measure them."""
        n, dev = len(motion), motion.device
        rough = torch.where(torch.rand(n, 1, device=dev) < 0.05, 4.0, 1.0)
        rough = torch.cat([rough, rough, torch.ones_like(rough), rough], -1)
        # A robot that stands is held in place by both feet.
        calm = torch.where(motion.abs().amax(-1, keepdim=True) < 0.004, 0.1, 1.0)
        noise = self.drift[ids] + self.size * rough * torch.randn(n, 4, device=dev)
        noisy = motion + calm * noise
        return torch.cat([noisy[:, :2] + (self.gain[ids] - 1) * motion[:, :2], noisy[:, 2:]], -1)
