"""Where the robot's legs and torso are, differentiable in its pose and joints.

The learned dynamics predict joints and the pelvis only. Everything that has to do with the
ground, which is clearances, foot speeds and most of the rewards, follows from this chain.
"""

from __future__ import annotations

import mujoco
import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from torch import nn

LINKS = ("pelvis", "torso_link", "left_knee_link", "right_knee_link",
         "left_ankle_roll_link", "right_ankle_roll_link")  # fmt: skip


def cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.cross(*torch.broadcast_tensors(a, b))


class Kinematics(nn.Module):
    """Positions, rotations and velocities of ``LINKS``.

    Bodies at the same depth of the tree are computed together. Every body but the pelvis
    hangs on one hinge at its origin, which is so for all links of the G1.
    """

    def __init__(self, model: mujoco.MjModel, joint_names: tuple[str, ...], prefix="robot/"):
        super().__init__()
        root = model.body(prefix + LINKS[0]).id
        order, depth = [root], {root: 0}
        for link in LINKS:
            chain, body = [], model.body(prefix + link).id
            while body not in depth:
                chain.append(body)
                body = int(model.body_parentid[body])
            for b in reversed(chain):
                depth[b] = depth[int(model.body_parentid[b])] + 1
                order.append(b)
        order.sort(key=lambda b: depth[b])  # stable, so parents stay ahead of their children
        place = {b: i for i, b in enumerate(order)}
        self.levels = max(depth.values())
        self.register_buffer(
            "links", torch.tensor([place[model.body(prefix + k).id] for k in LINKS])
        )
        for level in range(1, self.levels + 1):
            bodies = [b for b in order if depth[b] == level]
            joints = [int(model.body_jntadr[b]) for b in bodies]
            if any(model.body_jntnum[b] != 1 for b in bodies) or model.jnt_pos[joints].any():
                raise ValueError("every link must hang on one hinge at its origin")
            names = [model.joint(j).name.removeprefix(prefix) for j in joints]
            axis = torch.tensor(model.jnt_axis[joints]).float()
            skew = torch.linalg.cross(axis[:, None].expand(-1, 3, -1), torch.eye(3)[None])
            for name, value in (
                ("parent", torch.tensor([place[int(model.body_parentid[b])] for b in bodies])),
                ("joint", torch.tensor([joint_names.index(k) for k in names])),
                ("offset", torch.tensor(model.body_pos[bodies]).float()),
                ("turn", matrix_from_quat(torch.tensor(model.body_quat[bodies]).float())),
                ("axis", axis),
                ("skew", skew.transpose(-1, -2)),
            ):
                self.register_buffer(f"{name}{level}", value)

    def forward(self, pos, rot, q, vel, spin, qd) -> tuple[torch.Tensor, ...]:
        """World positions (..., 6, 3), rotations, linear and angular velocities of ``LINKS``.

        ``pos``, ``rot`` (a matrix), ``vel`` and ``spin`` are the pelvis's in the world frame.
        """
        eye = torch.eye(3, device=q.device, dtype=q.dtype)
        p, r, v, w = pos[..., None, :], rot[..., None, :, :], vel[..., None, :], spin[..., None, :]
        for level in range(1, self.levels + 1):
            get = lambda name, level=level: getattr(self, f"{name}{level}")  # noqa: E731
            parent, joint, skew = get("parent"), get("joint"), get("skew")
            rp, wp = r[..., parent, :, :], w[..., parent, :]
            arm = (rp @ get("offset")[..., None])[..., 0]
            angle = q[..., joint, None, None]
            bend = eye + torch.sin(angle) * skew + (1 - torch.cos(angle)) * (skew @ skew)
            rc = rp @ get("turn") @ bend
            axis = (rc @ get("axis")[..., None])[..., 0]
            p = torch.cat([p, p[..., parent, :] + arm], -2)
            v = torch.cat([v, v[..., parent, :] + cross(wp, arm)], -2)
            w = torch.cat([w, wp + axis * qd[..., joint, None]], -2)
            r = torch.cat([r, rc], -3)
        k = self.links
        return p[..., k, :], r[..., k, :, :], v[..., k, :], w[..., k, :]
