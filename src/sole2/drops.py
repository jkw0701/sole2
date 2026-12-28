"""Simulated foot drops: does a foot landing here hold? (paper, Sec. 3.1 and B)

The G1's foot hangs on its two PD-controlled ankle joints under a load that stands
in for the robot. It is released 1.5 cm above the terrain; 0.6 s later it holds,
or it has tipped, fallen or slipped.

The foot, ankle gains, torque limits and joint ranges are those of the walking
model. Values the paper does not give, chosen here: the load's height above the
ankle (0.12 m, read off Fig. 6), its rotational inertia and the damping of the
torque that keeps it upright.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.sim.randomization import expand_model_fields

from sole2.contact import RIM_POINTS, SOLE_POINTS, SOLE_RADIUS, SOLE_ROWS, TerrainContacts
from sole2.heightgrid import HeightGrid
from sole2.robot import LINKAGE_TORQUE

HOLD, TIP, FALL, SLIP = range(4)
OUTCOMES = ("hold", "tip", "fall", "slip")

LOAD_HEIGHT = 0.12
LOAD_INERTIA = 1.0
UPRIGHT_KP, UPRIGHT_KD, UPRIGHT_MAX = 400.0, 40.0, 200.0
FOOT_CENTRE = (0.039, 0.0, -0.035)
"""Middle of the sole in the ankle-roll frame."""

LINE, NEAR = 0.015, 0.003
"""A foot that touches less than 1.5 cm in some direction, to within 3 mm, rests on a line."""

DT = 0.005
STEPS = 120
RELEASE = 0.015

PATCH_X = np.array([-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12])
PATCH_Y = np.array([-0.06, -0.02, 0.02, 0.06])
"""The label model's 7 x 4 height grid around the foot centre, in the sole's yaw frame."""

BLUR = 0.02
NOMINAL_TOUCHDOWN = (0.15, 0.0, -0.3, 0.0, 0.0)
"""u0: foot velocity in the sole's yaw frame (m/s), sole roll and pitch (rad)."""


def _model() -> mujoco.MjModel:
    kp, kd = 2 * g1.STIFFNESS_5020, 2 * g1.DAMPING_5020
    armature, effort = 2 * g1.ARMATURE_5020, LINKAGE_TORQUE
    joint = f'armature="{armature}"'
    servo = f'kp="{kp}" kv="{kd}" forcerange="{-effort} {effort}"'
    robot = mujoco.MjModel.from_xml_path(str(g1.G1_XML))
    pitch, roll = robot.body("left_ankle_pitch_link").id, robot.body("left_ankle_roll_link").id

    def inertial(b: int) -> str:
        text = {
            "pos": robot.body_ipos[b], "quat": robot.body_iquat[b],
            "mass": robot.body_mass[[b]], "diaginertia": robot.body_inertia[b],
        }  # fmt: skip
        return " ".join(f'{k}="{" ".join(map(repr, v.tolist()))}"' for k, v in text.items())

    def limits(name: str) -> str:
        return 'range="{} {}"'.format(*robot.joint(name).range.tolist())

    offset = " ".join(map(repr, robot.body_pos[roll].tolist()))
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="{DT}" iterations="20" ls_iterations="30"
              integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody>
        <geom name="terrain" type="plane" size="0 0 1" contype="0" conaffinity="0"/>
        <body name="load" pos="0 0 5"><freejoint/>
          <inertial pos="0 0 0" mass="35" diaginertia="{LOAD_INERTIA} {LOAD_INERTIA} {LOAD_INERTIA}"/>
          <body name="ankle" pos="0 0 {-LOAD_HEIGHT}"><inertial {inertial(pitch)}/>
            <joint name="pitch" axis="0 1 0" {limits("left_ankle_pitch_joint")} {joint}/>
            <body name="foot" pos="{offset}"><inertial {inertial(roll)}/>
              <joint name="roll" axis="1 0 0" {limits("left_ankle_roll_joint")} {joint}/>
              <geom name="foot" type="sphere" size="0.001" mass="0" contype="0" conaffinity="0"
                    condim="3" priority="1"/>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="pitch" joint="pitch" {servo}/><position name="roll" joint="roll" {servo}/>
      </actuator>
    </mujoco>""")
    model.opt.ccd_iterations = 1
    return model


@wp.kernel
def _load_wrench(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    upright: wp.array[wp.quat],
    push: wp.array[wp.vec3],
    touched: wp.array[int],
    load: int,
    xfrc: wp.array2d[wp.spatial_vector],
):
    w = wp.tid()
    q = wp.quat(qpos[w, 4], qpos[w, 5], qpos[w, 6], qpos[w, 3])
    err = upright[w] * wp.quat_inverse(q)
    if err[3] < 0.0:
        err = -err
    axis, angle = wp.quat_to_axis_angle(err)
    omega = wp.quat_rotate(q, wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5]))
    torque = UPRIGHT_KP * angle * axis - UPRIGHT_KD * omega
    size = wp.length(torque)
    if size > UPRIGHT_MAX:
        torque *= UPRIGHT_MAX / size
    force = push[w] * float(touched[w])
    xfrc[w, load] = wp.spatial_vector(force[0], force[1], force[2], torque[0], torque[1], torque[2])


@wp.kernel
def _mark_contacts(nacon: wp.array[int], worldid: wp.array[int], now: wp.array[int]):
    i = wp.tid()
    if i < nacon[0]:
        now[worldid[i]] = 1


@wp.kernel
def _first_touch(
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    foot: int,
    centre: wp.vec3,
    now: wp.array[int],
    touched: wp.array[int],
    where: wp.array[wp.vec3],
):
    w = wp.tid()
    if now[w] == 1 and touched[w] == 0:
        touched[w] = 1
        where[w] = xpos[w, foot] + xmat[w, foot] @ centre


@dataclass
class Drops:
    """One batch of drops; every tensor has one row per drop."""

    patch: torch.Tensor
    """28 blurred heights relative to ``z_ref``, not clamped."""
    touchdown: torch.Tensor
    outcome: torch.Tensor
    where: torch.Tensor
    """x, y and yaw of the released sole."""
    z_ref: torch.Tensor
    physics: torch.Tensor
    """Friction, load in kg, push direction and push size over the load's weight."""


def half_width(x: torch.Tensor) -> torch.Tensor:
    """Half width of the sole at ``x`` in the ankle-roll frame; negative beyond its ends."""
    row, width = torch.tensor(SOLE_ROWS, device=x.device, dtype=x.dtype).T.contiguous()
    k = torch.searchsorted(row, x.contiguous()).clamp(1, len(row) - 1)
    t = ((x - row[k - 1]) / (row[k] - row[k - 1])).clamp(0, 1)
    w = width[k - 1] + t * (width[k] - width[k - 1])
    return torch.where((x < row[0] - 0.005) | (x > row[-1] + 0.005), -1.0, w + 0.005)


def sole_patch(device: str | torch.device) -> torch.Tensor:
    """The 28 patch points in the sole's frame."""
    gx, gy = np.meshgrid(PATCH_X, PATCH_Y, indexing="ij")
    return torch.tensor(np.stack([gx, gy], -1).reshape(-1, 2), dtype=torch.float, device=device)


def patch_points(where: torch.Tensor, patch: torch.Tensor | None = None) -> torch.Tensor:
    """World positions of the 28 patch points for soles at (x, y, yaw); (..., 28, 2).

    Code that is compiled passes ``sole_patch``, or it would make the points anew on the CPU.
    """
    p = sole_patch(where.device).to(where.dtype) if patch is None else patch
    c, s = torch.cos(where[..., 2:3]), torch.sin(where[..., 2:3])
    x = where[..., 0:1] + c * p[:, 0] - s * p[:, 1]
    y = where[..., 1:2] + s * p[:, 0] + c * p[:, 1]
    return torch.stack([x, y], -1)


class DropSim:
    def __init__(self, grid: HeightGrid, nworld: int):
        self.grid, self.nworld = grid, nworld
        self.device = grid.device
        self.blurred = grid.blurred(BLUR)
        self.mjm = _model()
        mjd = mujoco.MjData(self.mjm)
        mujoco.mj_forward(self.mjm, mjd)
        self.load, self.foot = self.mjm.body("load").id, self.mjm.body("foot").id
        with wp.ScopedDevice(str(self.device)):
            self.m = mjw.put_model(self.mjm)
            self.d = mjw.put_data(self.mjm, mjd, nworld=nworld, nconmax=10, njmax=48)
            expand_model_fields(
                self.m,
                nworld,
                ["body_mass", "body_subtreemass", "body_invweight0", "dof_invweight0",
                 "geom_friction", "actuator_acc0"],
            )  # fmt: skip
            foot_geom = self.mjm.geom("foot").id
            TerrainContacts(
                self.mjm, grid, self.mjm.geom("terrain").id, {self.foot: foot_geom}
            ).attach(self.m)
            self.upright = wp.zeros(nworld, dtype=wp.quat)
            self.push = wp.zeros(nworld, dtype=wp.vec3)
            self.now = wp.zeros(nworld, dtype=int)
            self.touched = wp.zeros(nworld, dtype=int)
            self.first = wp.zeros(nworld, dtype=wp.vec3)
            with wp.ScopedCapture() as capture:
                for _ in range(10):
                    self._step()
        self.graph = capture.graph
        self.sole = torch.tensor(SOLE_POINTS, device=self.device)
        self.rim = torch.tensor(RIM_POINTS, device=self.device)
        self.centre = torch.tensor(FOOT_CENTRE, device=self.device)
        low, high = self.mjm.jnt_range[1:3].T
        self.joint_low = torch.tensor(low, device=self.device, dtype=torch.float32)
        self.joint_high = torch.tensor(high, device=self.device, dtype=torch.float32)

    def _step(self) -> None:
        d = self.d
        wp.launch(
            _load_wrench,
            self.nworld,
            [d.qpos, d.qvel, self.upright, self.push, self.touched, self.load],
            [d.xfrc_applied],
        )
        mjw.step(self.m, d)
        self.now.zero_()
        wp.launch(_mark_contacts, d.naconmax, [d.nacon, d.contact.worldid], [self.now])
        wp.launch(
            _first_touch,
            self.nworld,
            [d.xpos, d.xmat, self.foot, wp.vec3(*FOOT_CENTRE), self.now],
            [self.touched, self.first],
        )

    def _set_masses(self, load: torch.Tensor, friction: torch.Tensor) -> None:
        wp.to_torch(self.m.body_mass)[:, self.load] = load
        wp.to_torch(self.m.geom_friction)[:, self.mjm.geom("foot").id, 0] = friction
        with wp.ScopedDevice(str(self.device)):
            mjw.set_const(self.m, self.d)

    def sample(self, xy: torch.Tensor, rng: torch.Generator) -> Drops:
        """Drop the foot at world points ``xy`` with random yaw, speed, tilt and physics."""
        n = self.nworld

        def u(low: float, high: float) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, device=self.device, generator=rng)

        yaw = u(-np.pi, np.pi)
        touchdown = torch.stack(
            [u(-0.2, 0.5), u(-0.2, 0.2), -u(0.05, 0.6), u(-0.15, 0.15), u(-0.15, 0.15)], -1
        )
        physics = torch.stack([u(0.3, 1.2), u(17.5, 52.5), u(-np.pi, np.pi), u(0, 0.3)], -1)
        return self.run(torch.cat([xy, yaw[:, None]], -1), touchdown, physics, u(0.25, 0.4))

    def run(
        self,
        where: torch.Tensor,
        touchdown: torch.Tensor,
        physics: torch.Tensor,
        stride: torch.Tensor,
    ) -> Drops:
        yaw = where[:, 2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        zero = torch.zeros_like(yaw)
        behind = where[:, :2] - stride[:, None] * torch.stack([c, s], -1)
        z_ref = self.grid.sample(behind)
        heights = self.grid.sample(patch_points(where), self.blurred) - z_ref[:, None]

        roll, pitch = touchdown[:, 3], touchdown[:, 4]
        cy, sy, cp, sp = c, s, torch.cos(pitch), torch.sin(pitch)
        cr, sr = torch.cos(roll), torch.sin(roll)
        rot = torch.stack(
            [
                cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                -sp, cp * sr, cp * cr,
            ], -1,
        ).view(-1, 3, 3)  # fmt: skip
        ankle = torch.cat([where[:, :2], zero[:, None]], -1) - rot @ self.centre
        points = ankle[:, None] + self.sole @ rot.transpose(1, 2)
        gap = points[..., 2] - SOLE_RADIUS - self.grid.sample(points[..., :2])
        ankle[:, 2] += RELEASE - gap.amin(1)

        # The load stands upright over the pitch axis, which is above the roll axis.
        up = float(-self.mjm.body_pos[self.foot][2])
        axis = torch.stack([cy * sp, sy * sp, cp], -1)
        load = ankle + up * axis
        load[:, 2] += LOAD_HEIGHT

        qpos, qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        half = yaw / 2
        qpos[:, :3] = load
        qpos[:, 3:7] = torch.stack([torch.cos(half), zero, zero, torch.sin(half)], -1)
        qpos[:, 7], qpos[:, 8] = pitch, roll
        qvel.zero_()
        vx, vy, vz = touchdown[:, 0], touchdown[:, 1], touchdown[:, 2]
        qvel[:, :3] = torch.stack([c * vx - s * vy, s * vx + c * vy, vz], -1)
        wp.to_torch(self.d.ctrl)[:] = qpos[:, 7:9]
        wp.to_torch(self.d.qacc_warmstart).zero_()
        wp.to_torch(self.upright)[:] = torch.stack(
            [zero, zero, torch.sin(half), torch.cos(half)], -1
        )
        weight = physics[:, 1] * 9.81 * physics[:, 3]
        direction = physics[:, 2]
        wp.to_torch(self.push)[:] = torch.stack(
            [weight * torch.cos(direction), weight * torch.sin(direction), zero], -1
        )
        self.touched.zero_()
        self.first.zero_()
        self._set_masses(physics[:, 1], physics[:, 0])
        for _ in range(STEPS // 10):
            wp.capture_launch(self.graph)
        return Drops(heights, touchdown, self._outcome(yaw, z_ref), where, z_ref, physics)

    def _support_width(self, pos: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        """Width of the area under the foot: least extent of the points it can touch.

        These are the terrain vertices under the sole's face and the points of its
        rim, as in the contact model, as far as they are within ``NEAR`` of touching.
        """
        g = self.grid
        i, j, _, _ = g.index((pos + rot @ self.centre)[:, :2])
        k = torch.arange(-5, 7, device=self.device)
        i = (i[:, None, None] + k[:, None]).clamp(0, g.heights.shape[0] - 1).expand(-1, 12, 12)
        j = (j[:, None, None] + k).clamp(0, g.heights.shape[1] - 1).expand(-1, 12, 12)
        vertex = torch.stack([g.x0 + i * g.cell, g.y0 + j * g.cell, g.heights[i, j]], -1)
        local = (vertex.flatten(1, 2) - pos[:, None]) @ rot
        under = (local[..., 1].abs() <= half_width(local[..., 0])) & (
            (local[..., 2] - self.centre[2]).abs() < NEAR
        )
        rim = pos[:, None] + self.rim @ rot.transpose(1, 2)
        touch = rim[..., 2] - SOLE_RADIUS - g.sample(rim[..., :2]) < NEAR
        points = torch.cat([local[..., :2], self.rim[None, :, :2].expand(len(pos), -1, -1)], 1)
        on = torch.cat([under, touch], 1)[..., None]
        angle = torch.arange(12, device=self.device) * np.pi / 12
        reach = points @ torch.stack([torch.cos(angle), torch.sin(angle)])
        extent = reach.masked_fill(~on, -1e3).amax(1) - reach.masked_fill(~on, 1e3).amin(1)
        return extent.amin(1).clamp(min=0)

    def _outcome(self, yaw: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
        d = self.d
        with wp.ScopedDevice(str(self.device)):
            mjw.kinematics(self.m, d)
        pos = wp.to_torch(d.xpos)[:, self.foot]
        rot = wp.to_torch(d.xmat)[:, self.foot].view(-1, 3, 3)
        qpos = wp.to_torch(d.qpos)
        centre = pos + rot @ self.centre
        touched = wp.to_torch(self.touched).bool()
        first = wp.to_torch(self.first)

        fall = ~touched | (centre[:, 2] < z_ref - 0.25) | ~torch.isfinite(qpos).all(-1)

        pitch = torch.asin((-rot[:, 2, 0]).clamp(-1, 1))
        roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
        w, x, y, z = qpos[:, 3:7].unbind(-1)
        tilt = torch.acos((1 - 2 * (x * x + y * y)).clamp(-1, 1))
        joints = qpos[:, 7:9]
        stop = ((joints < self.joint_low + 0.005) | (joints > self.joint_high - 0.005)).any(-1)
        tip = (
            (roll.abs() > np.radians(15))
            | (pitch.abs() > np.radians(25))
            | (tilt > np.radians(10))
            | stop
            | (self._support_width(pos, rot) < LINE)
        )
        slip = (centre[:, :2] - first[:, :2]).norm(dim=-1) > 0.04
        out = torch.full_like(z_ref, HOLD, dtype=torch.uint8)
        out[slip] = SLIP
        out[tip] = TIP
        out[fall] = FALL
        return out
