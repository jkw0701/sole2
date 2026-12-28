"""A learned, differentiable model of how the robot moves (paper, Sec. 3.3 and Table 14).

It predicts how velocities change in one control step; poses are integrated from them, so
every prediction is a posture that the robot can have. The terrain is given, not learned:
the network sees the clearances of soles, knees and shins and the pelvis's height above the
ground around it. Structure, losses and optimizers follow SuperMimic (Liao et al., 2026,
github.com/HybridRobotics/supermimic, Apache-2.0); the code here is written for this robot's
task, whose motors, delays and pushes it knows.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_mul
from rsl_rl.modules import EmpiricalNormalization
from torch import nn

from sole2.contact import RIM_POINTS, SOLE_RADIUS
from sole2.drops import FOOT_CENTRE
from sole2.heightgrid import HeightGrid
from sole2.kinematics import Kinematics

JOINTS = 29
STATE = 13 + 2 * JOINTS
"""Pelvis position and quaternion, joint angles, pelvis velocities in the world, joint speeds."""
PARTS = (3, 4, JOINTS, 3, 3, JOINTS)
SHIN = ((0.0, 0.0, 0.0), (0.0, 0.0, -0.15))
"""Points on the knee link whose clearance the model sees."""
AROUND = 0.25
"""Spacing (m) of the 5 x 3 ground points below the pelvis."""
CONTACT = 0.001
"""A foot whose lowest rim point is closer to the ground than this stands on it. On flat ground
this agrees with the simulator's contacts in 98.8% of the control steps."""
SUBSTEPS = 4


def mlp(size: int, hidden: tuple[int, ...], out: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(size, h), nn.LayerNorm(h), nn.GELU()]
        size = h
    return nn.Sequential(*layers, nn.Linear(size, out))


@dataclass
class Body:
    """What a state and the terrain say about the robot; every field has a batch in front."""

    pos: torch.Tensor
    rot: torch.Tensor
    q: torch.Tensor
    vel: torch.Tensor
    spin: torch.Tensor
    qd: torch.Tensor
    torso: torch.Tensor  # rotation
    sole: torch.Tensor  # (2, 3) centres of the soles
    sole_vel: torch.Tensor
    sole_yaw: torch.Tensor
    rim: torch.Tensor  # (2, 16) clearances
    shin: torch.Tensor  # (2, 2)
    below: torch.Tensor  # (15,) height of the pelvis above the ground around it
    ground: torch.Tensor  # (2,) height of the ground under the soles

    @property
    def yaw(self) -> torch.Tensor:
        return torch.atan2(self.rot[..., 1, 0], self.rot[..., 0, 0])

    @property
    def clearance(self) -> torch.Tensor:
        return self.rim.amin(-1)

    @property
    def on(self) -> torch.Tensor:
        return self.clearance < CONTACT

    def ahead(self, v: torch.Tensor) -> torch.Tensor:
        """World vectors (..., 3) in the pelvis's yaw frame."""
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        while c.dim() < v.dim() - 1:
            c, s = c[..., None], s[..., None]
        x, y, z = v.unbind(-1)
        return torch.stack([c * x + s * y, c * y - s * x, z], -1)


class Observer(nn.Module):
    """Turns states into ``Body``: the same code for the simulator's and for imagined ones."""

    def __init__(self, chain: Kinematics, grid: HeightGrid):
        super().__init__()
        self.chain, self.grid = chain, grid
        x, y = torch.arange(-2, 3) * AROUND, torch.arange(-1, 2) * AROUND
        around = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).view(-1, 2)
        for name, value in (
            ("rims", torch.tensor(RIM_POINTS)), ("centre", torch.tensor(FOOT_CENTRE)),
            ("shins", torch.tensor(SHIN)), ("around", around.float()),
        ):  # fmt: skip
            self.register_buffer(name, value, persistent=False)

    def forward(self, state: torch.Tensor) -> Body:
        pos, quat, q, vel, spin, qd = state.split(PARTS, -1)
        rot = matrix_from_quat(quat)
        p, r, v, w = self.chain(pos, rot, q, vel, spin, qd)
        foot = r[..., 4:, :, :]
        arm = foot @ self.centre
        rim = p[..., 4:, None, :] + self.rims @ foot.transpose(-1, -2)
        shin = p[..., 2:4, None, :] + self.shins @ r[..., 2:4, :, :].transpose(-1, -2)
        yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])[..., None]
        c, s = torch.cos(yaw), torch.sin(yaw)
        x, y = self.around.unbind(-1)
        near = pos[..., None, :2] + torch.stack([c * x - s * y, s * x + c * y], -1)
        sole = p[..., 4:, :] + arm
        return Body(
            pos=pos, rot=rot, q=q, vel=vel, spin=spin, qd=qd,
            torso=r[..., 1, :, :],
            sole=sole,
            sole_vel=v[..., 4:, :] + torch.linalg.cross(w[..., 4:, :], arm),
            sole_yaw=torch.atan2(foot[..., 1, 0], foot[..., 0, 0]),
            rim=rim[..., 2] - SOLE_RADIUS - self.grid.sample(rim[..., :2]),
            shin=shin[..., 2] - self.grid.sample(shin[..., :2]),
            below=pos[..., 2:] - self.grid.sample(near),
            ground=self.grid.sample(sole[..., :2]),
        )  # fmt: skip


@dataclass
class Machine:
    """What differs between the robots and stays the same all through training."""

    kp: torch.Tensor
    kd: torch.Tensor
    limit: torch.Tensor
    bias: torch.Tensor  # of the joint encoders
    other: torch.Tensor  # friction, torso mass and its centre, scaled to about -1..1

    def __getitem__(self, ids) -> Machine:
        return Machine(*(getattr(self, f.name)[ids] for f in fields(self)))

    @classmethod
    def of(cls, env) -> Machine:
        robot, model = env.scene["robot"], env.sim.model
        names = {n: int(i) for a in robot.actuators
                 for n, i in zip(a.target_names, a.global_ctrl_ids, strict=True)}  # fmt: skip
        ctrl = torch.tensor([names[n] for n in robot.joint_names], device=env.device)
        torso = robot.indexing.body_ids[robot.body_names.index("torso_link")]
        geom = robot.indexing.geom_ids[robot.geom_names.index("left_foot4_collision")]
        mass = env.sim.get_default_field("body_mass")[torso]
        centre = env.sim.get_default_field("body_ipos")[torso]
        n = env.num_envs
        full = lambda x: x.expand(n, *x.shape[1:]).clone()  # noqa: E731
        other = [
            (full(model.geom_friction)[:, geom, :1] - 0.75) / 0.45,
            (full(model.body_mass)[:, torso, None] - mass - 1.0) / 2.0,
            (full(model.body_ipos)[:, torso] - centre) / 0.05,
        ]
        return cls(
            kp=full(model.actuator_gainprm)[:, ctrl, 0],
            kd=-full(model.actuator_biasprm)[:, ctrl, 2],
            limit=full(model.actuator_forcerange)[:, ctrl, 1],
            bias=robot.data.encoder_bias.clone(),
            other=torch.cat(other, -1),
        )


class Motors(nn.Module):
    """Joint targets from actions, late by 0 to 2 control steps, and the torque they cause."""

    def __init__(self, scale: torch.Tensor, offset: torch.Tensor):
        super().__init__()
        self.register_buffer("scale", scale.clone())
        self.register_buffer("offset", offset.clone())

    def target(self, sent: torch.Tensor, lag: torch.Tensor, robot: Machine) -> torch.Tensor:
        """``sent`` holds the newest three actions (..., 3, 29), the newest first."""
        late = torch.nn.functional.one_hot(lag, 3).to(sent.dtype)
        return (late[..., None] * sent).sum(-2) * self.scale + self.offset - robot.bias

    def torque(self, target, q, qd, robot: Machine) -> torch.Tensor:
        drive = robot.kp * (target - q) - robot.kd * qd
        return drive.clamp(-robot.limit, robot.limit)


class Dynamics(nn.Module):
    def __init__(self, observer: Observer, motors: Motors, dt: float, hidden=(2048, 2048, 2048)):
        super().__init__()
        self.observer, self.motors, self.dt = observer, motors, dt
        self.pose_share = (SUBSTEPS + 1) / (2 * SUBSTEPS)
        size = 9 + 2 * JOINTS + 2 * 32 + 4 + 15 + 3 * JOINTS + 5 + 3
        self.norm = Normalizer(size)
        self.net = mlp(size, hidden, 6 + JOINTS)
        self.register_buffer("unit", torch.tensor([0.1] * 3 + [0.3] * 3 + [1.0] * JOINTS))

    def features(self, body: Body, sent, lag, push, robot: Machine) -> torch.Tensor:
        target = self.motors.target(sent, lag, robot)
        torque = self.motors.torque(target, body.q, body.qd, robot)
        rim = body.rim.flatten(-2)
        inside = lambda v: (body.rot.transpose(-1, -2) @ v[..., None])[..., 0]  # noqa: E731
        return torch.cat(
            [
                body.rot[..., 2, :], inside(body.vel), inside(body.spin), body.q, body.qd,
                # Contact is a matter of millimetres, swinging one of decimetres.
                rim.clamp(-0.1, 0.5), torch.tanh(rim / 0.01),
                body.shin.flatten(-2).clamp(-0.1, 0.5), body.below.clamp(0, 1.5),
                target - body.q, torque / robot.limit, robot.kd / robot.kp * 10,
                robot.other, inside(push) / 100,
            ], -1,
        )  # fmt: skip

    def forward(self, state, body: Body, sent, lag, push, robot: Machine) -> torch.Tensor:
        """The state one control step (20 ms) later."""
        x = self.norm(self.features(body, sent, lag, push, robot))
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            change = self.net(x)
        return self.integrate(state, body, change.float() * self.unit)

    def integrate(self, state, body: Body, change: torch.Tensor) -> torch.Tensor:
        """Semi-implicit steps under a constant acceleration, as the simulator takes them."""
        pos, quat, q, vel, spin, qd = state.split(PARTS, -1)
        dv, dw, dqd = change.split((3, 3, JOINTS), -1)
        dv = (body.rot @ dv[..., None])[..., 0]
        dw = (body.rot @ dw[..., None])[..., 0]
        c, dt = self.pose_share, self.dt
        half = 0.5 * dt * (spin + c * dw)
        turn = torch.cat([torch.ones_like(half[..., :1]), half], -1)
        quat = quat_mul(turn, quat)
        return torch.cat(
            [
                pos + dt * (vel + c * dv), quat / quat.norm(dim=-1, keepdim=True),
                q + dt * (qd + c * dqd), vel + dv, spin + dw, qd + dqd,
            ], -1,
        )  # fmt: skip


class Normalizer(EmpiricalNormalization):
    """Keeps its tensors in place, so that compiled code goes on reading them."""

    @torch.no_grad()
    def learn(self, x: torch.Tensor) -> None:
        std, training = self._std, self.training
        self.train()
        self.update(x)
        self.train(training)
        std.copy_(self._std)
        self._std = std


NOMINAL = {"pos": 0.01, "turn": 0.02, "q": 0.1, "qd": 3.14}
"""Errors that count as much as each other (SuperMimic's values): m, rad, rad and rad/s."""


def model_error(guess: torch.Tensor, truth: torch.Tensor) -> dict[str, torch.Tensor]:
    """Mean squared error of each group of channels."""
    a, b = guess.split(PARTS, -1), truth.split(PARTS, -1)
    turn = 0.5 * (matrix_from_quat(a[1]) - matrix_from_quat(b[1])).square().sum((-1, -2))
    return {
        "pos": (a[0] - b[0]).square().mean(), "turn": turn.mean() / 9,
        "q": (a[2] - b[2]).square().mean(), "qd": (a[5] - b[5]).square().mean(),
    }  # fmt: skip


def model_loss(errors: dict[str, torch.Tensor]) -> torch.Tensor:
    width = {"pos": 3, "turn": 9, "q": JOINTS, "qd": JOINTS}
    total = sum(errors[k] * width[k] / NOMINAL[k] ** 2 for k in width)
    return total / sum(width.values())
