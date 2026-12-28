"""Walking inside the learned model, with rewards whose gradients reach the policy.

``score`` rates a step of the simulator and an imagined one alike. The weights of velocity,
turning, staying up, footholds and gait symmetry are those of the paper (Table 14 and Sec. K).
It only names the other penalties; their sizes are those of ``sole2.task``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from mjlab.utils.lab_api.math import wrap_to_pi
from torch import nn

from sole2.dynamics import Body, Dynamics, Machine
from sole2.gaze import View
from sole2.labels import TerrainLabel
from sole2.maps import to_world
from sole2.walk import SCAN_EVERY, STANDING, proprio_frame, with_errors

WEIGHTS = {
    "velocity": 2.0, "turning": 1.0, "alive": 0.25,
    "leaning": -1.0, "vertical_velocity": -0.2, "rocking": -0.02, "action_rate": -0.05,
    "low_affordance": -1.0, "joint_limits": -10.0, "torques": -5e-6, "off_pose": -1.0, "foot_slip": -0.5,
    "low_swing": -0.5, "narrow_stance": -2.0, "low_pelvis": -1.0, "stepping_in_place": -0.5,
    "flight": -2.0,
}  # fmt: skip
"""Per second."""
UNEVEN = -0.3
"""Per touchdown, for a step that is longer or shorter than the other foot's last one."""
BEST = sum(w for w in WEIGHTS.values() if w > 0)
SOFT = 0.004
"""Metres over which a foot's contact fades in the rewards, so that they have a slope."""


@dataclass
class Task:
    """What a robot is to do and what its feet did; every field has a batch in front."""

    speed: torch.Tensor  # (2,) along and across the pelvis's heading
    heading: torch.Tensor
    turn_rate: torch.Tensor  # of the heading that is to be kept
    stand: torch.Tensor
    air: torch.Tensor  # (2,) control steps since each foot stood, 0 while it does
    lead: torch.Tensor  # (2,) how far each foot landed ahead of the other
    stance_z: torch.Tensor  # (2,) height at which each foot stands or stood last
    ref: torch.Tensor  # (2,) the other foot's one when each foot landed
    symmetric: torch.Tensor  # the ground allows even steps
    high: torch.Tensor  # stepping down half a metre is no fall there

    def command(self, yaw: torch.Tensor) -> torch.Tensor:
        turn = wrap_to_pi(self.heading - yaw).clamp(-1, 1)
        go = torch.cat([self.speed, turn[..., None]], -1)
        return torch.where(self.stand[..., None], 0.0, go)

    def after(self, body: Body, dt: float) -> tuple[Task, torch.Tensor, torch.Tensor]:
        """The task one step later, how uneven the steps were that ended now, and which did."""
        on = body.on
        touchdown = on & (self.air >= 2)
        ahead = torch.stack([torch.cos(self.heading), torch.sin(self.heading)], -1)
        between = ((body.sole[..., 0, :2] - body.sole[..., 1, :2]) * ahead).sum(-1)
        lead = torch.stack([between, -between], -1)
        gap = torch.where(touchdown, lead - self.lead.flip(-1), 0.0)
        uneven = (1 - torch.exp(-((gap / 0.08) ** 2))).sum(-1)
        straight = (
            self.symmetric
            & ~self.stand
            & (self.speed[..., 0] > 0.2)
            & (self.speed[..., 1].abs() < 0.2)
        )
        later = Task(
            speed=self.speed, heading=wrap_to_pi(self.heading + self.turn_rate * dt),
            turn_rate=self.turn_rate, stand=self.stand,
            air=torch.where(on, 0.0, self.air + 1),
            lead=torch.where(touchdown, lead.detach(), self.lead),
            stance_z=torch.where(on, body.sole[..., 2].detach(), self.stance_z),
            ref=torch.where(touchdown, self.stance_z.flip(-1), self.ref),
            symmetric=self.symmetric, high=self.high,
        )  # fmt: skip
        return later, uneven * straight, touchdown

    def __getitem__(self, ids) -> Task:
        return Task(*(getattr(self, f.name)[ids] for f in fields(self)))


class Score(nn.Module):
    """Rewards per second of one control step, term by term."""

    def __init__(self, q0, tolerance, limits: torch.Tensor):
        super().__init__()
        for name, value in (("q0", q0), ("tolerance", tolerance), ("low", limits[:, 0]),
                            ("high", limits[:, 1])):  # fmt: skip
            self.register_buffer(name, value.clone())

    def forward(self, body: Body, task: Task, logit, command, action, before, torque) -> dict:
        """``body`` and ``task`` are those after the step, ``command`` is what came before it.

        ``logit`` is the label model's for each sole where it is now.
        """
        v = body.ahead(body.vel)
        spin = (body.rot.transpose(-1, -2) @ body.spin[..., None])[..., 0]
        lean = body.rot[..., 2, :2].square().sum(-1) + body.torso[..., 2, :2].square().sum(-1)
        soft = torch.sigmoid((SOFT / 2 - body.clearance) / (SOFT / 4))
        slide = body.sole_vel[..., :2]
        swing = (slide.square().sum(-1) + 1e-6).sqrt().clamp(max=3)
        apart = ((body.sole[..., 0, :2] - body.sole[..., 1, :2]).square().sum(-1) + 1e-6).sqrt()
        height = body.pos[..., 2] - task.stance_z.amax(-1)
        beyond = (self.low - body.q).clamp(min=0) + (body.q - self.high).clamp(min=0)
        # In proportion to the speed: with one width for all, standing in front of an obstacle
        # earned most of the reward for slow walks, and fast ones gave no slope to start again.
        width = (0.6 * command[..., :2].norm(dim=-1)).clamp(min=0.25).square()
        pace = torch.exp(-(v[..., :2] - command[..., :2]).square().sum(-1) / width)
        return {
            "velocity": pace,
            # Only for those who also walk as told: with a full reward for keeping the course,
            # standing was better than any obstacle that is passed less than about 60% of the time.
            "turning": pace * torch.exp(-(body.spin[..., 2] - command[..., 2]).square() / 0.25),
            "alive": torch.ones_like(height),
            "leaning": 1 - torch.exp(-lean / 2 / 0.2),
            "vertical_velocity": body.vel[..., 2].square().clamp(max=4),
            "rocking": spin[..., :2].square().sum(-1).clamp(max=50),
            "action_rate": (action - before).square().sum(-1),
            "low_affordance": (((2 - logit) / 8).clamp(0, 1) * body.on).sum(-1),
            "joint_limits": beyond.sum(-1),
            "torques": torque.square().sum(-1),
            "off_pose": 1 - torch.exp(-((body.q - self.q0) / self.tolerance).square().mean(-1)),
            "foot_slip": (slide.square().sum(-1).clamp(max=4) * soft).sum(-1),
            "low_swing": (((0.06 - body.clearance) / 0.06).clamp(0, 1) * swing * (1 - soft)).sum(
                -1
            ),
            "narrow_stance": ((0.14 - apart) / 0.14).clamp(0, 1),
            "low_pelvis": ((0.62 - height) / 0.1).clamp(0, 1),
            "stepping_in_place": (1 - soft).sum(-1) * task.stand,
            # Both feet off the ground: without this the policy learned to hop on both at once,
            # which passes the benchmark, and which even steps do not rule out.
            "flight": 1 - torch.exp(-(body.clearance.amin(-1) - 0.002).clamp(min=0) / 0.02),
        }


def fallen(body: Body, task: Task) -> torch.Tensor:
    """Probability that the robot falls here: the limits of ``Walk`` with soft edges."""
    z, base = body.pos[..., 2], task.stance_z.amin(-1)
    centre = body.below[..., body.below.shape[-1] // 2]
    beneath = torch.minimum(z - centre, body.ground.amin(-1))
    base = torch.where(task.high, torch.minimum(base, beneath), base)
    sunk = (task.ref - body.sole[..., 2]) * (body.on & ~task.high[..., None])
    beyond = torch.stack(
        [
            (0.3 - (z - base)) / 0.3, (0.12 - centre) / 0.12,
            (0.342 - body.rot[..., 2, 2]) / 0.342, (sunk.amax(-1) - 0.5) / 0.5,
        ], -1,
    )  # fmt: skip
    return torch.sigmoid(beyond.amax(-1) / 0.05)


def misstep(logit: torch.Tensor, touchdown: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Probability that a touchdown ends the episode: 0 for those rated above ``threshold``."""
    short = (torch.logit(threshold) - logit).clamp(min=0) * touchdown
    return 1 - torch.exp(-short.sum(-1) / 0.25)


@dataclass
class Moment:
    """An imagined robot between two steps."""

    state: torch.Tensor
    body: Body
    task: Task
    sent: torch.Tensor  # (2, 29) the last two actions, the newest first
    frames: torch.Tensor  # (10, 93) what the policy felt, the newest last
    lag: torch.Tensor
    imu_error: torch.Tensor
    robot: Machine
    view: View | None = None  # the map, for policies that read one


class Imagination(nn.Module):
    """Steps robots through the learned model and says what policy and critic see."""

    def __init__(self, dynamics: Dynamics, score: Score, label: TerrainLabel, slowest: int):
        super().__init__()
        self.dynamics, self.score = dynamics, score
        self.dt, self.label, self.slowest = dynamics.dt, label, slowest
        # What the critic knows of the ground: a grid around the pelvis, a finer one at each sole.
        x, y, k = torch.arange(17) * 0.1 - 0.4, torch.arange(11) * 0.1 - 0.5, torch.arange(-2, 3)
        for name, a, b in (("wide", x, y), ("near", k * 0.05, k * 0.05)):
            points = torch.stack(torch.meshgrid(a, b, indexing="ij"), -1).view(-1, 2)
            self.register_buffer(name, points, persistent=False)

    def rating(self, body: Body, ref: torch.Tensor) -> torch.Tensor:
        """Logits of the label model for the soles where they are, on the true terrain."""
        return self.label(torch.cat([body.sole[..., :2], body.sole_yaw[..., None]], -1), ref)

    def feel(self, body: Body, action, imu_error, robot: Machine) -> torch.Tensor:
        into = body.rot.transpose(-1, -2)
        spin = (into @ body.spin[..., None])[..., 0]
        bend = body.q + robot.bias - self.score.q0
        return with_errors(proprio_frame(spin, -body.rot[..., 2, :], bend, body.qd, action),
                           imu_error)  # fmt: skip

    def told(self, m: Moment) -> tuple[torch.Tensor, torch.Tensor]:
        """Proprioception and command."""
        return m.frames.flatten(-2), m.task.command(m.body.yaw)

    def known(self, m: Moment) -> torch.Tensor:
        """The critic's input: the truth, without errors or delays."""
        b, t = m.body, m.task
        into = b.rot.transpose(-1, -2)
        feet = b.ahead(b.sole - b.pos[..., None, :])
        late = torch.nn.functional.one_hot(m.lag, 3).to(b.q.dtype)
        n, base = len(b.pos), t.stance_z.amax(-1, keepdim=True)
        pose = torch.cat([b.pos[:, :2], b.yaw[:, None]], -1)
        wide = to_world(self.wide.expand(n, -1, -1), pose)
        near = to_world((feet[..., None, :2] + self.near).flatten(1, 2), pose)
        ground = self.dynamics.observer.grid.sample(torch.cat([wide, near], 1)) - base
        return torch.cat(
            [
                t.command(b.yaw), t.stand[..., None].to(b.q.dtype),
                b.rot[..., 2, :], b.ahead(b.vel), 0.25 * (into @ b.spin[..., None])[..., 0],
                b.q - self.score.q0, 0.05 * b.qd,
                feet.flatten(-2), b.ahead(b.sole_vel).flatten(-2),
                b.clearance, torch.tanh(b.clearance / 0.01), b.below,
                0.1 * t.air.clamp(max=50), t.lead,
                0.25 * m.sent.flatten(-2), late, m.robot.other,
                ground.clamp(-1, 1), b.pos[:, 2:] - base,
                0.1 * self.rating(b, t.ref).clamp(-10, 10),
            ], -1,
        )  # fmt: skip

    def step(self, m: Moment, action, push, evenness, threshold):
        """The next moment, the reward of the step and the probability that it ended the walk."""
        dyn = self.dynamics
        sent = torch.cat([action[..., None, :], m.sent], -2)
        state = dyn(m.state, m.body, sent, m.lag, push, m.robot)
        body = dyn.observer(state)
        target = dyn.motors.target(sent, m.lag, m.robot)
        torque = dyn.motors.torque(target, m.body.q, m.body.qd, m.robot)
        command = m.task.command(m.body.yaw.detach())
        task, uneven, touchdown = m.task.after(body, self.dt)
        logit = self.rating(body, task.ref)
        terms = self.score(body, task, logit, command, action, m.sent[..., 0, :], torque)
        reward = self.dt * sum(WEIGHTS[k] * x for k, x in terms.items())
        reward = reward + evenness * UNEVEN * uneven
        frame = self.feel(body, action, m.imu_error, m.robot)
        frames = torch.cat([m.frames[..., 1:, :], frame[..., None, :]], -2)
        view = m.view
        if view is not None:
            pose = torch.cat([body.pos[:, :2], body.yaw[:, None]], -1)
            view = view.after(pose, body.pos[:, 2] - STANDING, self.slowest, SCAN_EVERY)
        later = Moment(state, body, task, sent[..., :2, :], frames, m.lag, m.imu_error, m.robot,
                       view)  # fmt: skip
        over = 1 - (1 - fallen(body, task)) * (1 - misstep(logit, touchdown, threshold))
        return later, reward, over
