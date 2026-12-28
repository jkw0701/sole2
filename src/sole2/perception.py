"""Maps made by the encoder from simulated sensors on the walking robots, as on the real one."""

from __future__ import annotations

import torch

from sole2.encoder import STATE, Encoder
from sole2.heightgrid import HeightGrid
from sole2.labels import LabelModel
from sole2.maps import NX, NY, RES, X0, Y0, to_frame
from sole2.odometry import OdometryNoise
from sole2.sensors import VOXEL_NX, VOXEL_NY, VOXEL_X0, VOXEL_Y0, Poses, Sensors, body_capsules

CHUNK = 256
"""Sweeps encoded at once; batches are filled up to it because sizes that change are slow."""
OFF_X, OFF_Y = round((X0 - VOXEL_X0) / RES), round((Y0 - VOXEL_Y0) / RES)
"""Where the part of the map that the policy reads starts in the encoder's grid."""
WIDE_Y0, WIDE_NX, WIDE_NY = -1.0, 80, 50
"""A larger part, x from -1.0 to 2.2 m and y from -1 to 1 m: a robot that walks on in imagination
reads farther ahead in the map it had at the start."""
WIDE_OFF = round((WIDE_Y0 - VOXEL_Y0) / RES)


class EncodedMap:
    """One sensor pair and one encoder memory per robot."""

    def __init__(
        self,
        env,
        grid: HeightGrid,
        model: LabelModel,
        path: str,
        standing: float,
        noisy: bool = True,
        leaks: float = 0.0,
    ):
        n, dev = env.num_envs, env.device
        self.robot, self.noisy, self.nominal = env.scene["robot"], noisy, model.nominal
        self.encoder = Encoder.load(path, dev).to(memory_format=torch.channels_last)
        self.sensors = Sensors(grid, n, standing, noisy, leaks)
        names, a, b, r = body_capsules(env.sim.mj_model, prefix="robot/")
        order = list(self.robot.body_names)
        self.bodies = torch.tensor([order.index(k) for k in names], device=dev)
        self.torso = order.index("torso_link")
        self.a, self.b, self.r = (torch.tensor(x, device=dev) for x in (a, b, r))
        zeros = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
        self.state = torch.zeros(n, STATE, VOXEL_NX, VOXEL_NY, device=dev, dtype=torch.float16)
        self.odometry, self.motion = OdometryNoise(n, dev), zeros(4)
        self.last_torso = zeros(7)
        self.start, self.end, self.pelvis, self.yaw = zeros(7), zeros(7), zeros(3), zeros()
        self.cap_a, self.cap_b = zeros(len(r), 3), zeros(len(r), 3)
        self.scale = zeros() + 1.0
        self.new = torch.ones(n, dtype=torch.bool, device=dev)
        self.wide: torch.Tensor | None = None  # (n, 3, 80, 50) if somebody wants the larger part

    def reset(self, ids: torch.Tensor) -> None:
        """Robots ``ids`` start over with other sensors and an empty memory."""
        self.sensors.reset(ids)
        self.state[ids] = 0
        self.odometry.reset(ids)
        self.new[ids] = True
        spread = 0.3 * float(self.noisy)
        self.scale[ids] = torch.exp(spread * torch.randn(len(ids), device=self.scale.device))

    def capture(self, scan: torch.Tensor) -> None:
        """A sweep of the robots in the mask ``scan`` ends now."""
        ids = scan.nonzero()[:, 0]
        if not len(ids):
            return
        data = self.robot.data
        pos, quat = data.body_link_pos_w[ids], data.body_link_quat_w[ids]
        torso = torch.cat([pos[:, self.torso], quat[:, self.torso]], -1)
        yaw = data.heading_w[ids]
        self.start[ids] = torch.where(self.new[ids, None], torso, self.last_torso[ids])
        pelvis = data.root_link_pos_w[ids]
        before = torch.cat([self.pelvis[ids, :2], self.yaw[ids, None]], -1)
        turn, rise = yaw - self.yaw[ids], pelvis[:, 2] - self.pelvis[ids, 2]
        turn = torch.atan2(torch.sin(turn), torch.cos(turn))
        way = to_frame(pelvis[:, None, :2], before)[:, 0]
        motion = torch.cat([way, turn[:, None], rise[:, None]], -1)
        motion = self.odometry(motion, ids) if self.noisy else motion
        self.motion[ids] = torch.where(self.new[ids, None], 0.0, motion)
        self.end[ids], self.yaw[ids], self.pelvis[ids] = torso, yaw, pelvis
        w, v = quat[:, self.bodies, :1], quat[:, self.bodies, 1:]
        for ends, out in ((self.a, self.cap_a), (self.b, self.cap_b)):
            t = 2 * torch.linalg.cross(v, ends.expand_as(v))
            out[ids] = pos[:, self.bodies] + ends + w * t + torch.linalg.cross(v, t)
        self.last_torso[ids] = torso
        self.new[ids] = False

    @torch.no_grad()
    def scan(self, ids: torch.Tensor, pose: torch.Tensor, z_ref: torch.Tensor):
        """Height, sigma and probability of holding for the last captured sweeps of ``ids``."""
        n = len(ids)
        nx, ny, off = (NX, NY, OFF_Y) if self.wide is None else (WIDE_NX, WIDE_NY, WIDE_OFF)
        out = torch.empty(n, 3, nx, ny, device=ids.device)
        for first in range(0, n, CHUNK):
            part = ids[first : first + CHUNK]
            m = len(part)
            at = Poses(self.start[part], self.end[part], self.pelvis[part], self.yaw[part],
                       self.cap_a[part], self.cap_b[part], self.r)  # fmt: skip
            counts = self.sensors.render(part, at)
            parts = (counts, self.motion[part], self.state[part])
            if m < CHUNK:
                parts = (torch.cat([x, x.new_zeros(CHUNK - m, *x.shape[1:])]) for x in parts)
            counts, motion, state = parts
            with torch.autocast("cuda", dtype=torch.bfloat16):
                counts = counts.to(memory_format=torch.channels_last)
                features, state = self.encoder(counts, motion, state)
                height, log_var = self.encoder.heights(features)
                box = (slice(None), slice(None), slice(OFF_X, OFF_X + nx), slice(off, off + ny))
                hold = self.encoder.affordance_map(features[box], self.nominal)
            self.state[part] = state[:m].half()
            height, log_var = height[box[:1] + box[2:]].float(), log_var[box[:1] + box[2:]].float()
            sigma = torch.exp(0.5 * log_var)
            out[first : first + m] = torch.stack([height, sigma, hold.float()], 1)[:m]
        out[:, 1] *= self.scale[ids, None, None]
        if self.wide is not None:
            self.wide[ids] = out.to(self.wide.dtype)
            out = out[:, :, :NX, OFF_Y - off : OFF_Y - off + NY]
        return out.unbind(1)
