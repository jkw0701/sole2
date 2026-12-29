"""Export of the trained networks and the control loop that runs them outside training.

``export`` writes a folder with policy.onnx, encoder.onnx and robot.json, the constants
that both networks were trained with. ``Controller`` is the robot's control loop with ONNX
Runtime, using only what the robot measures; the C++ controller follows it step by step.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from sole2.drops import NOMINAL_TOUCHDOWN
from sole2.encoder import STATE, Encoder
from sole2.maps import NX, NY, RES, X0, Y0, smooth
from sole2.odometry import CORNERS, Odometry
from sole2.perception import OFF_X, OFF_Y
from sole2.policy import FRAME, HISTORY, LOOKUPS, PROPRIO, READING, Reader, SoleActor
from sole2.robot import ACTION_SCALE, MACHINE_TYPE, MOTOR_SPEED, robot_cfg
from sole2.sensors import (
    CAMERA_MOUNT,
    FOV_H,
    FOV_W,
    IMAGE_H,
    IMAGE_W,
    LIDAR_MOUNT,
    VOXEL_NX,
    VOXEL_NY,
    VOXEL_NZ,
    VOXEL_X0,
    VOXEL_XY,
    VOXEL_Y0,
    VOXEL_Z,
    VOXEL_Z0,
    body_capsules,
)  # fmt: skip
from sole2.walk import STANDING

SCALES = {"gyro": 0.25, "gravity": 1.0, "joint_pos": 1.0, "joint_vel": 0.05, "action": 0.25}
"""Factors on the parts of one step of proprioception, in this order (see Walk)."""
ANCHOR = {"halt": 1.0, "gain": 0.3, "leash": 0.25, "fade": 0.5}
"""How the controller holds a standing robot in its place (see Anchor): seconds that it gets to
come to a halt; lean taken for an error (rad) per metre that it has crept; how far (m) that
counts at most; seconds in which the largest correction builds up or fades."""
COURSE = {"gain": 0.6, "leash": 0.3}
"""How it keeps a robot that walks sideways or back on its course (see Course): m/s that are added
to the command per metre that the robot is off, and how far off (m) counts at most."""


class DeployPolicy(nn.Module):
    """Proprioception, command, age of the map and the map to joint actions.

    Policies of both trainers take and give the same, so the controllers need not tell them apart.
    Of the lookups they give the next touchdowns only, not those that a policy places freely.
    """

    def __init__(self, checkpoint: dict):
        super().__init__()
        self.free = "actor_state_dict" not in checkpoint
        if self.free:
            self._load_free(checkpoint)
        else:
            self._load_ppo(checkpoint)
        self.eval()

    def _load_free(self, checkpoint: dict) -> None:
        """A policy of ``scripts/train_model.py``."""
        from sole2.firstorder import Stepper
        from sole2.gaze import FreeReader

        if checkpoint["cfg"].get("encoder") is None:
            raise ValueError("this policy was trained without a map, on level ground only")
        self.actor, self.reader = Stepper(tuple(checkpoint["cfg"]["actor"])), FreeReader()
        self.actor.load_state_dict(checkpoint["actor"])
        self.reader.query.load_state_dict(checkpoint["walk"]["query"])

    def _load_ppo(self, checkpoint: dict) -> None:
        obs = TensorDict(
            {"proprio": torch.zeros(1, PROPRIO), "reading": torch.zeros(1, READING)}, 1
        )
        std = checkpoint["actor_state_dict"]["distribution.std_param"]
        self.actor = SoleActor(
            obs, {"actor": ("proprio", "reading")}, "actor", len(std),
            hidden_dims=(1024, 512, 256), activation="elu", obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )  # fmt: skip
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.reader = Reader()
        self.reader.query.load_state_dict(checkpoint["walk"]["query"])

    def forward(self, proprio, command, age, values):
        _, lookups, coarse = self.reader.look(proprio, command, age, values)
        reading = self.reader.collect(command, age, values, lookups, coarse)
        if self.free:
            return self.actor(torch.cat([proprio, reading], -1)), lookups[:, :LOOKUPS]
        x = self.actor.obs_normalizer(torch.cat([proprio, reading], -1))
        x = torch.cat([x[:, :PROPRIO], self.actor.compress(x[:, PROPRIO:])], -1)
        return self.actor.mlp(x), lookups


class DeployEncoder(nn.Module):
    """One sweep's voxel counts and the motion since the last one to the policy's map (1, 4, 60, 40)."""

    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder.cpu().float()
        self.register_buffer("nominal", torch.tensor(NOMINAL_TOUCHDOWN))

    def forward(self, counts, motion, state):
        features, state = self.encoder(counts, motion, state)
        near = features[:, :, OFF_X : OFF_X + NX, OFF_Y : OFF_Y + NY]
        height, log_var = self.encoder.heights(near)
        hold = self.encoder.affordance_map(near, self.nominal)
        values = torch.stack([height, torch.exp(0.5 * log_var), smooth(height), hold], 1)
        return values, state


def robot_constants() -> dict:
    """Joint order, gains and frames of the training robot."""
    robot = robot_cfg().build()
    model = robot.spec.compile()
    names = [
        model.joint(j).name
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    order = [model.jnt_qposadr[model.joint(n).id] for n in names]
    gains = {}
    for k in range(model.nu):
        joint = model.joint(model.actuator_trnid[k, 0]).name
        gains[joint] = (
            model.actuator_gainprm[k, 0],
            -model.actuator_biasprm[k, 2],
            model.actuator_forcerange[k, 1],
        )
    return {
        "machine_type": MACHINE_TYPE,
        "joints": names,
        "default_pos": [float(model.key_qpos[0][a]) for a in order],
        "action_scale": [float(_match(ACTION_SCALE, n)) for n in names],
        "kp": [float(gains[n][0]) for n in names],
        "kd": [float(gains[n][1]) for n in names],
        "torque_limit": [float(gains[n][2]) for n in names],
        "speed_limit": [float(_match(MOTOR_SPEED, n)) for n in names],
        "joint_range": [[float(v) for v in model.joint(n).range] for n in names],
        "standing_height": STANDING,
        "scales": SCALES,
        "history": HISTORY,
        "policy_dt": 0.02,
        "anchor": ANCHOR,
        "course": COURSE,
        "sweep_dt": 0.1,
        "lidar_mount": LIDAR_MOUNT,
        "camera_mount": CAMERA_MOUNT,
        "depth_image": [IMAGE_H, IMAGE_W],
        "voxels": {"x0": VOXEL_X0, "y0": VOXEL_Y0, "z0": VOXEL_Z0, "xy": VOXEL_XY, "z": VOXEL_Z,
                   "shape": [VOXEL_NZ, VOXEL_NX, VOXEL_NY]},
        "map": {"x0": X0, "y0": Y0, "res": RES, "shape": [NX, NY]},
        "legs": [_chain(model, names, f"{side}_ankle_roll_link") for side in ("left", "right")],
        "torso": _chain(model, names, "torso_link"),
        "sole_corners": CORNERS,
        "imu": model.site("imu_in_pelvis").pos.tolist(),
        "bodies": _bodies(model, names),
        "capsules": _capsules(model),
        "camera_fov": [FOV_W, FOV_H],
    }  # fmt: skip


def _chain(model: mujoco.MjModel, joints: list[str], end: str) -> list[dict]:
    """Links from the pelvis to the body ``end``: place in the parent link, joint and its axis."""
    links, body = [], model.body(end).id
    while model.body(body).name != "pelvis":
        j = model.body_jntadr[body]
        links.append({
            "joint": joints.index(model.joint(j).name),
            "pos": model.body_pos[body].tolist(),
            "quat": model.body_quat[body].tolist(),
            "axis": model.jnt_axis[j].tolist(),
        })  # fmt: skip
        body = model.body_parentid[body]
    return links[::-1]


def _bodies(model: mujoco.MjModel, joints: list[str]) -> list[dict]:
    """All links from the pelvis on, parents first."""
    out = []
    for body in range(1, model.nbody):
        j = model.body_jntadr[body]
        moves = body > 1 and j >= 0
        out.append({
            "name": model.body(body).name,
            "parent": int(model.body_parentid[body]) - 1,
            "pos": model.body_pos[body].tolist(),
            "quat": model.body_quat[body].tolist(),
            "joint": joints.index(model.joint(j).name) if moves else -1,
            "axis": model.jnt_axis[j].tolist() if moves else [0.0, 0.0, 0.0],
        })  # fmt: skip
    return out


def _capsules(model: mujoco.MjModel) -> list[dict]:
    """The shape that hides the ground from the sensors, as in training."""
    return [
        {"body": model.body(n).id - 1, "a": a.tolist(), "b": b.tolist(), "radius": float(r)}
        for n, a, b, r in zip(*body_capsules(model), strict=True)
    ]


def _match(table: dict[str, float], joint: str) -> float:
    """The value of the pattern that names ``joint``."""
    return next(v for pattern, v in table.items() if re.fullmatch(pattern, joint))


def export(checkpoint: str | Path, encoder: str | Path | None, out: str | Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    policy = DeployPolicy(torch.load(checkpoint, map_location="cpu", weights_only=False))
    example = (
        torch.zeros(1, PROPRIO),
        torch.zeros(1, 3),
        torch.zeros(1, 1),
        torch.zeros(1, 4, NX, NY),
    )
    torch.onnx.export(
        policy, example, str(out / "policy.onnx"), opset_version=18, dynamo=False,
        input_names=["proprio", "command", "age", "map"], output_names=["action", "lookups"],
    )  # fmt: skip
    if encoder:
        export_encoder(encoder, out)
    made_from = {"policy": str(checkpoint), "encoder": str(encoder) if encoder else None}
    constants = {"made_from": made_from, **robot_constants()}
    (out / "robot.json").write_text(json.dumps(constants, indent=1))


def export_encoder(encoder: str | Path, out: Path) -> None:
    model = DeployEncoder(Encoder.load(encoder, "cpu")).eval()
    example = (
        torch.zeros(1, VOXEL_NZ, VOXEL_NX, VOXEL_NY), torch.zeros(1, 4),
        torch.zeros(1, STATE, VOXEL_NX, VOXEL_NY),
    )  # fmt: skip
    torch.onnx.export(
        model, example, str(out / "encoder.onnx"), opset_version=18, dynamo=False,
        input_names=["counts", "motion", "state"], output_names=["map", "new_state"],
    )  # fmt: skip


def matrix(quat) -> np.ndarray:
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = quat
    return np.array(
        [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    )  # fmt: skip


def follow(links: list[dict], q: np.ndarray):
    """Rotation and position of a chain's end, and its joints' axes and anchors, in the pelvis frame."""
    rot, pos, axes, anchors = np.eye(3), np.zeros(3), [], []
    for link in links:
        pos, rot = pos + rot @ link["pos"], rot @ matrix(link["quat"])
        axis, half = np.array(link["axis"]), 0.5 * q[link["joint"]]
        axes.append(rot @ axis)
        anchors.append(pos)
        rot = rot @ matrix([np.cos(half), *(np.sin(half) * axis)])
    return rot, pos, np.array(axes), np.array(anchors)


def foot_force(links: list[dict], q: np.ndarray, tau: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Force of the ground on a foot, in the pelvis frame, that the leg's torques hold up.

    The leg's own weight and inertia are left out. Slightly damped, for nearly straight knees.
    """
    _, _, axes, anchors = follow(links, q)
    jacobian = np.concatenate([np.cross(axes, at - anchors), axes], 1).T  # (6, 6)
    torque = np.array([tau[link["joint"]] for link in links])
    return -np.linalg.solve(jacobian @ jacobian.T + 1e-5 * np.eye(6), jacobian @ torque)[:3]


class Anchor:
    """Keeps a robot that is told to stand from creeping away.

    With an attitude sensor that is a degree wrong, or on a slope, it leans a little to one side
    and steps after itself at some 5 cm/s. The policy cannot tell, but the legs measure the way.
    The further the robot has come from its place, the more of its lean is taken for an error.
    Whoever pushes or pulls it further than ``leash`` moves its place along.
    """

    def __init__(self, halt: float, gain: float, leash: float, fade: float):
        self.halt, self.gain, self.leash, self.fade = halt, gain, leash, fade
        self.reset()

    def reset(self) -> None:
        self.place, self.stood, self.shift = np.zeros(2), 0.0, np.zeros(2)

    def update(self, stand: bool, moved: np.ndarray, dt: float) -> np.ndarray:
        """What to add to the measured x and y of gravity; ``moved`` comes from ``Odometry``."""
        self.stood = self.stood + dt if stand else 0.0
        if self.stood <= self.halt:
            self.place = moved[:2].copy()
        way = moved[:2] - self.place
        way *= min(1.0, self.leash / max(np.linalg.norm(way), 1e-9))
        self.place = moved[:2] - way
        c, s = math.cos(moved[2]), math.sin(moved[2])
        wanted = self.gain * np.array([c * way[0] + s * way[1], c * way[1] - s * way[0]])
        most = self.gain * self.leash * dt / self.fade
        self.shift = self.shift + np.clip(wanted - self.shift, -most, most)
        return self.shift


class Course:
    """Keeps a robot that walks sideways or back on the course that the stick asks for.

    An attitude sensor that is a degree wrong and motors that differ take it 15 to 20 degrees off
    to one side, more than when it walks ahead, because it is slower. The policy cannot tell, but
    the legs measure the way. The further the robot has come off its course, up to ``leash``, the
    more it is told to go back there. How fast it gets on is left to the policy.
    """

    def __init__(self, gain: float, leash: float):
        self.gain, self.leash = gain, leash
        self.reset()

    def reset(self) -> None:
        self.off, self.last = np.zeros(2), None  # from the robot to its course; where it was

    def update(self, command, moved: np.ndarray) -> np.ndarray:
        """The command (ahead, left, turning) to walk by; ``moved`` comes from ``Odometry``."""
        command, at = np.array(command, dtype=float), moved[:2].copy()
        step, self.last = at - (at if self.last is None else self.last), at
        if command[1] == 0 and command[0] >= 0:  # stands or goes straight ahead
            self.off = np.zeros(2)
            return command
        c, s = math.cos(moved[2]), math.sin(moved[2])
        turn = np.array([[c, -s], [s, c]])
        way = turn @ command[:2] / np.linalg.norm(command[:2])
        off = self.off - step
        off = off - (off @ way) * way
        self.off = off * min(1.0, self.leash / max(np.linalg.norm(off), 1e-9))
        command[:2] += self.gain * self.off @ turn
        return command


class Controller:
    """The control loop of the robot: a policy step every 20 ms.

    Maps come from ``Mapper`` (deploy/mapper.py), which on the robot is another process.
    """

    def __init__(self, folder: str | Path):
        import onnxruntime as ort

        folder = Path(folder)
        self.robot = json.loads((folder / "robot.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # many simulations run side by side
        self.policy = ort.InferenceSession(
            str(folder / "policy.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.q0 = np.array(self.robot["default_pos"], dtype=np.float32)
        self.scale = np.array(self.robot["action_scale"], dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.action = np.zeros(len(self.q0), dtype=np.float32)
        self.history: np.ndarray | None = None
        self.map = np.zeros((1, 4, NX, NY), dtype=np.float32)
        self.odometry, self.loads = Odometry(self.robot["imu"]), np.zeros(2)
        self.anchor = Anchor(**self.robot["anchor"])
        self.course = Course(**self.robot["course"])
        self.lookups = np.zeros((LOOKUPS, 2), dtype=np.float32)

    def push(self, accel, quat, dt: float) -> None:
        """A reading of the IMU's accelerometer, 500 times a second."""
        self.odometry.push(np.asarray(accel), matrix(quat), dt)

    def feel(self, gyro, quat, q, tau) -> None:
        """Follow the pelvis, from the IMU, the joints and their torques."""
        rot, corners = matrix(quat), np.zeros((2, 4, 3))
        for i, links in enumerate(self.robot["legs"]):
            turn, at, _, _ = follow(links, q)
            corners[i] = at + np.array(self.robot["sole_corners"]) @ turn.T
            self.loads[i] = rot[2] @ foot_force(links, q, tau, corners[i].mean(0))
        self.odometry.update(corners @ rot.T, self.loads, gyro, rot)

    def act(self, gyro, quat, q, dq, command, age: float) -> np.ndarray:
        """Joint targets from the pelvis IMU (quaternion w, x, y, z), the joints and the command."""
        gravity = -matrix(quat)[2].astype(float)
        gravity[:2] += self.anchor.update(not np.any(command), self.odometry.moved, 0.02)
        command = self.course.update(command, self.odometry.moved)
        s = self.robot["scales"]
        frame = np.concatenate(
            [s["gyro"] * np.asarray(gyro), s["gravity"] * gravity, s["joint_pos"] * (q - self.q0),
             s["joint_vel"] * np.asarray(dq), s["action"] * self.action]
        ).astype(np.float32)  # fmt: skip
        assert frame.shape == (FRAME,)
        if self.history is None:
            self.history = np.repeat(frame[None], HISTORY, 0)
        else:
            self.history = np.concatenate([self.history[1:], frame[None]])
        feed = {"proprio": self.history.reshape(1, -1), "map": self.map,
                "command": np.asarray(command, dtype=np.float32).reshape(1, 3),
                "age": np.array([[age]], dtype=np.float32)}  # fmt: skip
        action, lookups = self.policy.run(None, feed)
        self.action, self.lookups = action[0], lookups[0]
        return self.q0 + self.scale * self.action
