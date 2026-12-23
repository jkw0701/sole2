"""Random 2 s walks of the G1's sensors over the terrain, to train the encoder (paper, Sec. 3.2).

No policy is involved: a rig moves along random paths. Its pelvis rises and falls with
the ground under it, it sways like a walking robot, and its limbs take random walking
poses that hide part of the ground from the sensors.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from sole2.drops import patch_points
from sole2.encoder import grid_centres
from sole2.labels import TerrainLabel
from sole2.maps import to_world
from sole2.robot import robot_cfg
from sole2.sensors import VOXEL_NX, VOXEL_NY, Poses, _quat_mul, body_capsules
from sole2.sticks import fastest

SWEEPS = 20
DT = 0.02
STANDING = 0.76
STEEP = 0.6
"""The rig steps over holes deeper than this instead of into them."""


class Postures:
    """Random walking poses: torso and body capsules relative to the pelvis, heading along x."""

    def __init__(self, count: int = 4096, device: str = "cuda", seed: int = 0):
        model = robot_cfg().build().spec.compile()
        data, rng = mujoco.MjData(model), np.random.default_rng(seed)
        names, a, b, r = body_capsules(model)
        bodies = np.array([model.body(n).id for n in names])
        torso = model.body("torso_link").id
        at = {model.joint(j).name: model.jnt_qposadr[j] for j in range(model.njnt)}
        out = {k: [] for k in ("torso", "a", "b")}
        for _ in range(count):
            q = model.key_qpos[0].copy()
            q[:3] = 0
            mujoco.mju_euler2Quat(
                q[3:7], np.array([rng.normal(0, 0.04), rng.normal(0.03, 0.07), 0]), "xyz"
            )
            phase, stride = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.5)
            for side, sign in (("left", 1.0), ("right", -1.0)):
                swing = sign * np.sin(phase)
                lift = max(0.0, sign * np.cos(phase))
                q[at[f"{side}_hip_pitch_joint"]] += (
                    -stride * swing - 0.6 * stride * lift + rng.normal(0, 0.05)
                )
                q[at[f"{side}_knee_joint"]] += 1.5 * stride * lift + abs(rng.normal(0, 0.08))
                q[at[f"{side}_shoulder_pitch_joint"]] += 0.6 * stride * swing + rng.normal(0, 0.15)
                for joint in (
                    "shoulder_roll",
                    "shoulder_yaw",
                    "elbow",
                    "wrist_roll",
                    "wrist_pitch",
                ):
                    q[at[f"{side}_{joint}_joint"]] += rng.normal(0, 0.12)
            for joint in ("yaw", "roll", "pitch"):
                q[at[f"waist_{joint}_joint"]] += rng.normal(0, 0.06)
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            rot = data.xmat[bodies].reshape(-1, 3, 3)
            out["torso"].append(np.r_[data.xpos[torso], data.xquat[torso]])
            out["a"].append(data.xpos[bodies] + np.einsum("cij,cj->ci", rot, a))
            out["b"].append(data.xpos[bodies] + np.einsum("cij,cj->ci", rot, b))
        self.torso, self.a, self.b = (
            torch.tensor(np.array(v), dtype=torch.float32, device=device) for v in out.values()
        )
        self.r = torch.tensor(r, device=device)


class Rig:
    """Draws walks and gives, for every sweep, the sensors' poses and the true answers."""

    def __init__(self, label: TerrainLabel, tile_centres: torch.Tensor, walks: int):
        self.label, self.grid, self.tiles, self.n = label, label.grid, tile_centres, walks
        self.device = label.grid.device
        self.postures = Postures(device=str(self.device))
        self.cells = grid_centres(self.device).view(-1, 2)
        k = torch.tensor([-0.1, -0.05, 0.0, 0.05, 0.1], device=self.device)
        self.around = torch.stack(torch.meshgrid(k, k, indexing="ij"), -1).view(-1, 2)
        self.soft = self.grid.blurred(0.05)

    def _u(self, low: float, high: float, *shape: int) -> torch.Tensor:
        return low + (high - low) * torch.rand(self.n, *shape, device=self.device)

    def support(self, xy: torch.Tensor) -> torch.Tensor:
        """Highest ground within 10 cm."""
        return self.grid.sample(xy[..., None, :] + self.around).amax(-1)

    def sites(self) -> torch.Tensor:
        """Points to walk over: anywhere, on edges, or where a foot would hold."""
        tile = self.tiles[torch.randint(len(self.tiles), (self.n,), device=self.device)]
        xy = tile[:, None] + self._u(-3.6, 3.6, 8, 2)
        edge = (self.grid.sample(xy, self.label.blurred) - self.grid.sample(xy, self.soft)).abs()
        where = torch.cat([xy, self._u(-math.pi, math.pi, 8, 1)], -1)
        hold = self.label(where, self.support(xy)) > 0
        kind = torch.randint(3, (self.n, 1), device=self.device)
        first = torch.zeros_like(edge)
        first[:, 0] = 1.0
        score = torch.where(kind == 0, first, torch.where(kind == 1, edge, hold.float()))
        return xy[torch.arange(self.n, device=self.device), score.argmax(1)]

    def inside(self) -> torch.Tensor:
        """Which walks have ended far enough from the outer edge to go on for another 2 s."""
        xy = self.pelvis[:, -1, :2]
        return ((xy > self.tiles.amin(0) - 1.5) & (xy < self.tiles.amax(0) + 1.5)).all(-1)

    def draw(
        self, xy=None, yaw=None, level=None, when=None, moving: bool = True, onward=None, rest=None,
        aside: float = 0.0, way: float | None = None,
    ) -> None:  # fmt: skip
        """New walks that pass over ``xy`` with heading ``yaw`` at sweep ``when`` (default: random).

        ``level`` is the stance height there. With ``moving`` the rig also moves within a sweep.
        Walks in the mask ``onward`` start where they ended; those in ``rest`` stand still. A
        share ``aside`` goes sideways, back or in between as fast as the robot's sticks allow,
        most of them for more than one draw; with ``way`` all go there (radians to the left).
        """
        n, dev, steps = self.n, self.device, int(SWEEPS * 0.1 / DT) + 1
        each = torch.arange(n, device=dev)
        none = torch.zeros(n, dtype=torch.bool, device=dev)
        onward, rest = none if onward is None else onward, none if rest is None else rest
        xy = self.sites() if xy is None else xy
        yaw = self._u(-math.pi, math.pi) if yaw is None else yaw
        when = torch.randint(5, SWEEPS + 1, (n,), device=dev) if when is None else when
        crouch = self._u(-0.07, 0.02, 1)
        posture = torch.randint(len(self.postures.torso), (n, SWEEPS + 1), device=dev)
        posture = torch.where(rest[:, None], posture[:, :1], posture)
        if onward.any():
            last = self.pelvis[:, -1], self.yaw[:, -1]
            xy = torch.where(onward[:, None], last[0][:, :2], xy)
            yaw, when = torch.where(onward, last[1], yaw), torch.where(onward, 0, when)
            crouch = torch.where(onward[:, None], self.crouch, crouch)
            stays = (onward & rest & self.rest)[:, None]
            posture = torch.where(stays, self.posture[:, -1:], posture)
        self.crouch, self.rest = crouch, rest
        # Velocities at three moments, joined by lines; most walks go forward.
        style = self._u(0, 1, 1)
        vx = torch.where(
            style < 0.8, self._u(0.1, 1.2, 3), torch.where(style < 0.9, 0.0, self._u(-0.5, 0.2, 3))
        )
        vy = 0.12 * torch.randn(n, 3, device=dev) + torch.where(
            style > 0.95, self._u(-0.4, 0.4, 1), 0.0
        )
        wz = (0.4 * torch.randn(n, 3, device=dev)).clamp(-1.2, 1.2)
        course = self._u(math.radians(15), math.pi) * torch.where(self._u(0, 1) < 0.5, -1.0, 1.0)
        course = torch.where(self._u(0, 1) < aside, course, torch.nan)
        if way is not None:
            course = torch.full_like(course, way)
        elif onward.any():
            course = torch.where(onward & (self._u(0, 1) < 0.75), self.course, course)
        self.course, there = course, ~course.isnan()[:, None]
        speed = fastest(course.nan_to_num())[:, None] * self._u(0.3, 1.1, 3)
        vx = torch.where(there, speed * torch.cos(course)[:, None], vx)
        vy = torch.where(there, speed * torch.sin(course)[:, None] + 0.3 * vy, vy)
        t = torch.arange(steps, device=dev) * DT
        k = (t / 1.0).long().clamp(max=1)
        f = t - k
        go = (~rest[:, None]).float()
        vx, vy, wz = (go * (v[:, k] * (1 - f) + v[:, k + 1] * f) for v in (vx, vy, wz))
        turn = torch.cumsum(wz * DT, 1)
        period, phase = self._u(0.35, 0.55, 1), self._u(0, 1, 1)
        beat = t / period + phase
        pivot = when * 5
        turn = turn - turn[each, pivot, None] + yaw[:, None]
        c, s = torch.cos(turn), torch.sin(turn)
        sway = go * self._u(0.0, 0.035, 1) * torch.sin(math.pi * beat)
        path = torch.stack([torch.cumsum((c * vx - s * vy) * DT, 1) - s * sway,
                            torch.cumsum((s * vx + c * vy) * DT, 1) + c * sway], -1)  # fmt: skip
        path = path - path[each, pivot, None] + xy[:, None]

        # Stance height at every step, spreading from the pivot; deep holes are stepped over.
        ground = self.support(path)
        step = beat.floor().long() - beat[:, :1].floor().long()
        count = int(step.max()) + 2
        start = (
            ((torch.arange(count, device=dev) - (beat[:, :1] % 1.0)) * period / DT).round().long()
        )
        levels = ground.gather(1, start.clamp(0, steps - 1))
        home = step[each, pivot]
        if level is not None:
            levels[each, home] = level
            levels[each, (home + 1).clamp(max=count - 1)] = level
        for k in range(1, count):
            for way in (1, -1):
                here, before = home + way * k, home + way * (k - 1)
                ok = (here >= 0) & (here < count)
                here, before = here.clamp(0, count - 1), before.clamp(0, count - 1)
                far = (levels[each, here] - levels[each, before]).abs() > STEEP
                levels[each, here] = torch.where(ok & far, levels[each, before], levels[each, here])
        part = beat % 1.0
        z = (
            levels.gather(1, step) * (1 - part)
            + levels.gather(1, (step + 1).clamp(max=count - 1)) * part
        )
        if level is not None:
            z = z + (level[:, None] - z[each, pivot, None])
        bob = go * self._u(0.0, 0.02, 1) * torch.cos(2 * math.pi * beat) + crouch
        if level is not None:  # the encoder's reference is then exactly the given level
            bob = bob * 0.0
        at = torch.arange(SWEEPS + 1, device=dev) * 5
        self.pelvis = torch.cat([path, (z + STANDING + bob)[..., None]], -1)[:, at]
        self.yaw = turn[:, at]
        if onward.any():
            self.pelvis[:, 0] = torch.where(onward[:, None], last[0], self.pelvis[:, 0])
        self.moving, self.posture = moving, posture

    def frame(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose (n, [x, y, yaw]) of the encoder's frame at the end of sweep ``k`` and its zero height."""
        pose = torch.cat([self.pelvis[:, k, :2], self.yaw[:, k, None]], -1)
        return pose, self.pelvis[:, k, 2] - STANDING

    def poses(self, k: int) -> Poses:
        """Where torso and limbs are during sweep ``k`` (1 to 20; 0: standing at the start)."""
        p = self.posture[:, k]
        end = self._place(k, self.postures.torso[p, None, :3])[:, 0]
        torso = torch.cat([end, self._turned(k, p)], -1)
        start = torso
        if self.moving and k > 0:
            before = self._place(k - 1, self.postures.torso[p, None, :3])[:, 0]
            start = torch.cat([before, self._turned(k - 1, p, lean=0.015)], -1)
        a, b = self._place(k, self.postures.a[p]), self._place(k, self.postures.b[p])
        return Poses(start, torso, self.pelvis[:, k], self.yaw[:, k], a, b, self.postures.r)

    def _place(self, k: int, points: torch.Tensor) -> torch.Tensor:
        """Points (n, c, 3) relative to the pelvis to the world at time ``k``."""
        c, s = torch.cos(self.yaw[:, k, None]), torch.sin(self.yaw[:, k, None])
        x, y, z = points.unbind(-1)
        return torch.stack([c * x - s * y, s * x + c * y, z], -1) + self.pelvis[:, k, None]

    def _turned(self, k: int, posture: torch.Tensor, lean: float = 0.0) -> torch.Tensor:
        """Torso quaternion (w, x, y, z) in the world, optionally leaning a little differently."""
        half = 0.5 * self.yaw[:, k]
        zero = torch.zeros_like(half)
        tilt = 0.5 * lean * torch.randn(self.n, 2, device=self.device)
        yaw = torch.stack([zero, zero, torch.sin(half), torch.cos(half)], -1)
        yaw = _quat_mul(yaw, torch.stack([tilt[:, 0], tilt[:, 1], zero, zero + 1], -1))
        q = self.postures.torso[posture, 3:]
        q = _quat_mul(yaw, torch.cat([q[:, 1:], q[:, :1]], -1))
        q = q / q.norm(dim=-1, keepdim=True)
        return torch.cat([q[:, 3:], q[:, :3]], -1)

    # --- True answers ---------------------------------------------------------------------

    def motion(self, k: int) -> torch.Tensor:
        """Motion (n, [dx, dy, yaw, stance height]) from sweep ``k - 1`` to ``k``, in the earlier frame."""
        d = self.pelvis[:, k] - self.pelvis[:, k - 1]
        c, s = torch.cos(self.yaw[:, k - 1]), torch.sin(self.yaw[:, k - 1])
        turn = self.yaw[:, k] - self.yaw[:, k - 1]
        return torch.stack(
            [c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], turn, d[:, 2]], -1
        )

    def heights(self, k: int) -> torch.Tensor:
        """True heights (n, 112, 80) of the map's cells."""
        pose, zero = self.frame(k)
        points = to_world(self.cells.expand(self.n, -1, -1), pose)
        true = self.grid.sample(points, self.label.blurred) - zero[:, None]
        return true.view(self.n, VOXEL_NX, VOXEL_NY)

    def affordance(self, k: int, points, yaw, touchdown) -> torch.Tensor:
        """The label's probability for soles at ``points`` (n, p, 2) of the frame, turned by ``yaw``."""
        pose, zero = self.frame(k)
        where = torch.cat([to_world(points, pose), (yaw + pose[:, 2:])[..., None]], -1)
        patch = self.grid.sample(patch_points(where), self.label.blurred) - zero[:, None, None]
        return torch.sigmoid(self.label.model(patch, touchdown))
