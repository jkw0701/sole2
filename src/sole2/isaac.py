"""The robot in Isaac Sim's physics engine (PhysX), to test the policy in another engine.

Training and ordinary MuJoCo share their way of computing contacts and motors, PhysX does it
differently. Only the physics is exchanged: ``Body.step`` takes the place of ``mujoco.mj_step`` and
leaves the new state in the same ``MjData``, from which the sensors and the robot's code go on.
"""

from __future__ import annotations

import io
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

from sole2 import terrain
from sole2.mjrobot import DT

ISAAC = Path(os.environ.get("ISAACSIM", Path.home() / "isaacsim"))
SERVER = Path(__file__).parents[2] / "scripts" / "physx_server.py"
SLOW = 0.2
"""Below this speed (rad/s) a joint's friction fades out."""


class Server:
    """Isaac Sim in a process of its own, for one robot at a time. It ends with this process."""

    def __init__(self):
        if not (ISAAC / "python.sh").exists():
            raise FileNotFoundError(f"no Isaac Sim in {ISAAC}: set $ISAACSIM to its folder")
        folder = Path(tempfile.mkdtemp(prefix="sole2_isaac_"))
        self.path = str(folder / "socket")
        self.log = tempfile.TemporaryFile("w+")  # noqa: SIM115
        self.process = subprocess.Popen(
            [ISAAC / "python.sh", SERVER, self.path, "--portable-root", folder],
            stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.PIPE,
        )  # fmt: skip
        while not os.path.exists(self.path):
            self.check()
            time.sleep(0.1)

    def check(self) -> None:
        """Complain if Isaac Sim has ended, with its last words."""
        if self.process.poll() is not None:
            self.log.seek(0)
            raise RuntimeError("Isaac Sim has ended:\n" + self.log.read()[-3000:])

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(30)
        self.log.close()


def describe(model: mujoco.MjModel, data: mujoco.MjData, heights: np.ndarray, centre) -> dict:
    """All that PhysX has to know about the robot, in its state ``data``, and its ground."""
    zero = mujoco.MjData(model)
    zero.qpos[:7] = data.qpos[:7]
    mujoco.mj_kinematics(model, zero)
    motor = np.argsort([model.actuator_trnid[k, 0] for k in range(model.nu)])  # by joint
    solid = np.flatnonzero((model.geom_contype > 0) & (model.geom_bodyid > 0))
    feet = [g for g in solid if "_foot" in model.geom(g).name]
    pairs = [(int(s) >> 16, int(s) & 0xFFFF) for s in model.exclude_signature]
    each, hinge = slice(1, model.nbody), slice(1, model.njnt)
    return {
        "dt": DT, "heights": heights, "centre": np.asarray(centre)[:2], "cell": terrain.CELL,
        "friction": model.geom_friction[feet[0], 0],
        "bodies": [model.body(b).name for b in range(1, model.nbody)], "pushed": "torso_link",
        "parent": model.body_parentid[each] - 1,
        "pos": zero.xpos[each], "turn": zero.xquat[each],
        "offset": model.body_pos[each], "offset_turn": model.body_quat[each],
        "mass": model.body_mass[each], "com": model.body_ipos[each],
        "inertia": model.body_inertia[each], "axes": model.body_iquat[each],
        "shape_body": model.geom_bodyid[solid] - 1, "shape_kind": model.geom_type[solid],
        "shape_size": model.geom_size[solid], "shape_pos": model.geom_pos[solid],
        "shape_turn": model.geom_quat[solid],
        "apart": np.array(pairs, dtype=int).reshape(-1, 2) - 1,
        "joints": [model.joint(j).name for j in range(1, model.njnt)],
        "axis": model.jnt_axis[hinge], "anchor": model.jnt_pos[hinge],
        "range": model.jnt_range[hinge], "armature": model.dof_armature[6:],
        "kp": model.actuator_gainprm[motor, 0], "kd": -model.actuator_biasprm[motor, 2],
        "limit": model.actuator_forcerange[motor, 1],
        "start": data.qpos[:7], "q": data.qpos[7:],
    }  # fmt: skip


class Body:
    """The robot of one walk."""

    def __init__(self, server: Server, model: mujoco.MjModel, heights: np.ndarray, centre):
        self.server, self.ground, self.link = server, (heights, centre), None
        self.torso = model.body("torso_link").id
        # Motors come in another order than joints.
        self.joint = np.array([model.actuator_trnid[k, 0] for k in range(model.nu)]) - 1
        self.imu = model.site("imu_in_pelvis").pos
        accel = model.sensor("imu_lin_acc")
        self.accel = slice(accel.adr[0], accel.adr[0] + 3)

    def _start(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        box = io.BytesIO()
        np.savez(box, **describe(model, data, *self.ground))
        self.link = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.link.connect(self.server.path)
        self.link.sendall(len(box.getvalue()).to_bytes(4, "little") + box.getvalue())
        self._receive(5)
        self.speed = self._imu_speed(data)

    def _receive(self, size: int) -> bytes:
        out = b""
        while len(out) < size:
            part = self.link.recv(size - len(out))
            if not part:
                time.sleep(1)
                self.server.check()
                raise RuntimeError("Isaac Sim has hung up")
            out += part
        return out

    def _imu_speed(self, data: mujoco.MjData) -> np.ndarray:
        """Velocity of the IMU along the axes of the world."""
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, data.qpos[3:7])
        return data.qvel[:3] + rot.reshape(3, 3) @ np.cross(data.qvel[3:6], self.imu)

    def step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Another 2 ms."""
        if self.link is None:
            self._start(model, data)
        target = np.empty(model.nu)
        target[self.joint] = data.ctrl
        stuck = -model.dof_frictionloss[6:] * np.tanh(data.qvel[6:] / SLOW)
        push = data.xfrc_applied[self.torso, :3]
        self.link.sendall(np.concatenate([target, stuck, push]).tobytes())
        state = np.frombuffer(self._receive(8 * 71))
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, state[3:7])
        rot = rot.reshape(3, 3)
        data.time += DT
        data.qpos[:7], data.qpos[7:] = state[:7], state[13:42]
        data.qvel[:3], data.qvel[3:6], data.qvel[6:] = state[7:10], state[10:13] @ rot, state[42:]
        mujoco.mj_kinematics(model, data)
        speed = self._imu_speed(data)
        data.sensordata[self.accel] = ((speed - self.speed) / DT + [0, 0, 9.81]) @ rot
        self.speed = speed
        # What the motors gave: PhysX holds their law at the end of the step.
        kp, kd = model.actuator_gainprm[:, 0], -model.actuator_biasprm[:, 2]
        q, dq = data.qpos[7:][self.joint], data.qvel[6:][self.joint]
        limit = model.actuator_forcerange[:, 1]
        data.actuator_force[:] = np.clip(kp * (data.ctrl - q) - kd * dq, -limit, limit)
        data.qfrc_actuator[6:][self.joint] = data.actuator_force

    def close(self) -> None:
        if self.link is not None:
            self.link.close()
