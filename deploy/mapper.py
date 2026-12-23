"""Map making on the robot: LiDAR points and depth images to the map that the policy reads.

Needs only numpy and ONNX Runtime, so that this folder runs on the robot as it is. It does
to real points what the simulated sensors did to those the encoder was trained on
(src/sole2/sensors.py): the gyroscope corrects a sweep's rotation but not its travel, and
points on the robot's own body are dropped.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MARGIN = 0.08
"""Points this close (m) to the capsules that stand for the robot's body belong to it.

The body's shell sticks out of them by up to 3 cm, a LiDAR that is mounted 1 degree wrong
misplaces the feet by 2 cm, and distances are noisy by 2 cm. A few points that slip through
look like a hump under the robot, where nothing else is seen, and it walks away from there.
"""
TURN_STEP = 0.005
KEPT = 0.5
"""Seconds of robot states that are remembered."""


@dataclass
class State:
    """What the controller knows about the robot at one moment."""

    time: float
    quat: np.ndarray  # pelvis attitude (w, x, y, z)
    q: np.ndarray  # joint angles
    moved: np.ndarray  # x, y, turn and rise since the start, measured by the legs


class Mapper:
    def __init__(self, folder: str | Path, providers=("CPUExecutionProvider",), threads: int = 4):
        import onnxruntime as ort

        folder = Path(folder)
        self.robot = json.loads((folder / "robot.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.encoder = ort.InferenceSession(
            str(folder / "encoder.onnx"), options, providers=list(providers)
        )
        r = self.robot
        self.bodies = [
            (b["parent"], np.array(b["pos"]), matrix(b["quat"]), b["joint"], np.array(b["axis"]))
            for b in r["bodies"]
        ]
        self.torso = [b["name"] for b in r["bodies"]].index("torso_link")
        cap = r["capsules"]
        self.cap_body = np.array([c["body"] for c in cap])
        self.cap_ends = np.array([[c["a"], c["b"]] for c in cap])  # (c, 2, 3)
        self.cap_radius = np.array([c["radius"] for c in cap])
        self.lidar, self.camera = (_mount(r[k]) for k in ("lidar_mount", "camera_mount"))
        v = r["voxels"]
        self.low = np.array([v["x0"], v["y0"], v["z0"]])
        self.size = np.array([v["xy"], v["xy"], v["z"]])
        self.shape = v["shape"]  # z, x, y
        high = self.low + self.size * [self.shape[1], self.shape[2], self.shape[0]]
        high[2] -= r["standing_height"]
        # No point farther from the LiDAR than this can fall into the voxels.
        self.reach = np.linalg.norm(np.maximum(np.abs(self.low), np.abs(high))) + 1.0
        self.rays = np.array(camera_rays(r), dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        shape = [d if isinstance(d, int) else 1 for d in self.encoder.get_inputs()[2].shape]
        self.memory = np.zeros(shape, dtype=np.float32)
        self.states: deque[State] = deque()
        self.last: np.ndarray | None = None

    def feel(self, state: State) -> None:
        """Remember the robot's state; called at every policy step."""
        self.states.append(state)
        while self.states[0].time < state.time - KEPT:
            self.states.popleft()

    def map(self, end, cloud, when, depth, taken) -> np.ndarray:
        """The map (1, 4, 60, 40) around the robot at time ``end``.

        ``cloud`` (m, 3) are the last sweep's points in the LiDAR's frame, ``when`` (m,) their
        times; ``depth`` (40, 64) is the distance along the camera's axis for each of its rays,
        0 where unknown, and ``taken`` its time.
        """
        counts = self.voxels(end, cloud, when, depth, taken)
        moved = self._at(end).moved
        before, self.last = moved if self.last is None else self.last, moved
        c, s, d = np.cos(before[2]), np.sin(before[2]), moved - before
        motion = [c * d[0] + s * d[1], c * d[1] - s * d[0], d[2], d[3]]
        feed = {
            "counts": counts[None],
            "motion": np.array([motion], np.float32),
            "state": self.memory,
        }
        values, self.memory = self.encoder.run(None, feed)
        return values

    def voxels(self, end, cloud, when, depth, taken) -> np.ndarray:
        """Point counts (40, 112, 80) in the level frame of the robot at time ``end``."""
        now = self._at(end)
        level = matrix(now.quat)
        yaw = np.arctan2(level[1, 0], level[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        rot, pos = self.place(now.q)
        origin = level @ pos[self.torso]

        far = np.einsum("ij,ij->i", cloud, cloud)
        near = (far > 0) & (far < self.reach**2)
        points, when = cloud[near] @ self.lidar[0].T + self.lidar[1], when[near]  # torso's frame
        keep = ~self._own(points, end)
        points, when = points[keep], when[keep]
        out = [self._turned(points, when) + origin]

        z = depth.reshape(-1)
        points = (self.rays * z[:, None])[z > 0] @ self.camera[0].T + self.camera[1]
        points = points[~self._own(points, end)]
        shot = self._at(taken)
        rot, pos = self.place(shot.q)
        level = matrix(shot.quat)
        # The legs' x and y are those of the start; the IMU's heading there was yaw - turn.
        a = yaw - now.moved[2]
        way = shot.moved - now.moved
        way = [
            np.cos(a) * way[0] - np.sin(a) * way[1],
            np.sin(a) * way[0] + np.cos(a) * way[1],
            way[3],
        ]
        out.append((points @ rot[self.torso].T + pos[self.torso]) @ level.T + way)

        p = np.concatenate(out) @ turn.T
        p[:, 2] += self.robot["standing_height"]
        cell = np.floor((p - self.low) / self.size).astype(np.int64)
        nz, nx, ny = self.shape
        cell = cell[((cell >= 0) & (cell < [nx, ny, nz])).all(1)]
        index = (cell[:, 2] * nx + cell[:, 0]) * ny + cell[:, 1]
        return np.bincount(index, minlength=nz * nx * ny).reshape(nz, nx, ny).astype(np.float32)

    def place(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Rotations and positions of all bodies in the pelvis frame."""
        rot, pos = np.empty((len(self.bodies), 3, 3)), np.empty((len(self.bodies), 3))
        for i, (parent, at, turn, joint, axis) in enumerate(self.bodies):
            if parent < 0:
                rot[i], pos[i] = np.eye(3), 0.0
                continue
            pos[i] = pos[parent] + rot[parent] @ at
            rot[i] = rot[parent] @ turn
            if joint >= 0:
                half = 0.5 * q[joint]
                rot[i] = rot[i] @ matrix([np.cos(half), *(np.sin(half) * axis)])
        return rot, pos

    def _own(self, points, end) -> np.ndarray:
        """Which points (torso frame) lie on the robot's body at some moment of the sweep."""
        near = np.flatnonzero((np.abs(points[:, 0]) < 0.9) & (np.abs(points[:, 1]) < 0.9))
        p = points[near].astype(np.float32)
        x, y, z = p.T
        hit = np.zeros(len(near), dtype=bool)
        for state in [s for s in self.states if end - 0.1 <= s.time <= end][::2]:
            rot, pos = self.place(state.q)
            back, at = rot[self.torso].T, pos[self.torso]
            ends = np.einsum("cij,cej->cei", rot[self.cap_body], self.cap_ends)
            ends = (ends + pos[self.cap_body][:, None] - at) @ back.T
            for (a, b), r in zip(ends.astype(np.float32), self.cap_radius + MARGIN):
                low, high = np.minimum(a, b) - r, np.maximum(a, b) + r
                box = (x > low[0]) & (x < high[0]) & (y > low[1]) & (y < high[1])
                i = np.flatnonzero(box & (z > low[2]) & (z < high[2]))
                axis, d = b - a, p[i] - a
                t = np.clip(d @ axis / max(axis @ axis, 1e-9), 0, 1)
                gap = d - t[:, None] * axis
                hit[i] |= np.einsum("ij,ij->i", gap, gap) < r * r
        own = np.zeros(len(points), dtype=bool)
        own[near] = hit
        return own

    def _at(self, time: float) -> State:
        """The robot's state at ``time``, between the two remembered around it."""
        times = [s.time for s in self.states]
        i = int(np.clip(np.searchsorted(times, time), 1, max(len(times) - 1, 1)))
        if len(times) == 1:
            return self.states[0]
        a, b = self.states[i - 1], self.states[i]
        f = float(np.clip((time - a.time) / max(b.time - a.time, 1e-6), 0, 1))
        quat = (1 - f) * a.quat + f * b.quat * np.sign(a.quat @ b.quat)
        return State(time, quat / np.linalg.norm(quat), (1 - f) * a.q + f * b.q,
                     (1 - f) * a.moved + f * b.moved)  # fmt: skip

    def _turned(self, points, when) -> np.ndarray:
        """Torso-frame points turned to the world's axes by the torso's attitude at their times."""
        order = np.argsort(when, kind="stable") if np.any(np.diff(when) < 0) else slice(None)
        points, when = points[order], when[order]
        if not len(when):
            return points
        states = [s for s in self.states if when[0] - 0.04 <= s.time <= when[-1] + 0.04]
        states = states or [self._at(when[-1])]
        times = np.array([s.time for s in states])
        turns = np.array(
            [quaternion(matrix(s.quat) @ self.place(s.q)[0][self.torso]) for s in states]
        )
        for k in range(1, len(turns)):
            turns[k] *= np.sign(turns[k] @ turns[k - 1]) or 1.0
        # Exact at these edges, a straight line between two rotation matrices in between.
        edges = np.arange(when[0], when[-1] + 2 * TURN_STEP, TURN_STEP)
        q = np.stack([np.interp(edges, times, turns[:, k]) for k in range(4)], -1)
        rots = [matrix(v / np.linalg.norm(v)).T for v in q]
        cuts = np.searchsorted(when, edges)
        out = np.empty_like(points)
        for k in range(len(edges) - 1):
            p = points[cuts[k] : cuts[k + 1]]
            f = (when[cuts[k] : cuts[k + 1]] - edges[k]) / TURN_STEP
            out[cuts[k] : cuts[k + 1]] = p @ rots[k] + f[:, None] * (p @ (rots[k + 1] - rots[k]))
        return out


def camera_rays(robot: dict) -> np.ndarray:
    """Directions (2560, 3) of the depth rays in the camera's frame (x forward, y left, z up)."""
    (h, w), (fov_w, fov_h) = robot["depth_image"], robot["camera_fov"]
    y = np.tan(0.5 * fov_w) * (1 - 2 * (np.arange(w) + 0.5) / w)
    z = np.tan(0.5 * fov_h) * (1 - 2 * (np.arange(h) + 0.5) / h)
    zz, yy = np.meshgrid(z, y, indexing="ij")
    return np.stack([np.ones_like(yy), yy, zz], -1).reshape(-1, 3)


def pick_depth(
    image: np.ndarray, fx: float, fy: float, cx: float, cy: float, robot: dict
) -> np.ndarray:
    """The depth rays' values (40, 64) from a full depth image in metres with these intrinsics."""
    rays = camera_rays(robot)
    u = np.rint(cx - fx * rays[:, 1]).astype(int)
    v = np.rint(cy - fy * rays[:, 2]).astype(int)
    inside = (u >= 0) & (u < image.shape[1]) & (v >= 0) & (v < image.shape[0])
    z = np.where(
        inside, image[np.clip(v, 0, image.shape[0] - 1), np.clip(u, 0, image.shape[1] - 1)], 0.0
    )
    # As in training, the camera is trusted between 0.28 and 3 m.
    return np.where((z > 0.28) & (z < 3.0), z, 0.0).reshape(robot["depth_image"])


def matrix(quat) -> np.ndarray:
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = quat
    return np.array(
        [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    )  # fmt: skip


def quaternion(m: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) of a rotation matrix."""
    k = np.array(
        [[m[0, 0] + m[1, 1] + m[2, 2], m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]],
         [0, m[0, 0] - m[1, 1] - m[2, 2], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]],
         [0, 0, m[1, 1] - m[0, 0] - m[2, 2], m[1, 2] + m[2, 1]],
         [0, 0, 0, m[2, 2] - m[0, 0] - m[1, 1]]]
    )  # fmt: skip
    return np.linalg.eigh(k + np.triu(k, 1).T)[1][:, -1]


def _mount(mount) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and position of a sensor in the torso frame from (position, (roll, pitch, yaw))."""
    pos, (r, p, y) = mount
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rot = np.array(
        [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
         [-sp, cp * sr, cp * cr]]
    )  # fmt: skip
    return rot, np.array(pos)
