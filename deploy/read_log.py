"""Reads the logs of sole_ctrl and sums up its walks.

Usage: python read_log.py MODEL_DIR LOG.steps ...    prints a summary
In Python: steps, maps = read("logs/20261222_190353")    structured numpy arrays

For every walk: how far and how fast, by the legs and the IMU, and how many footsteps landed
where the last map before them expected a foot to hold (the paper reports 24 of 27).
For every time the robot was told to stand: how far it moved, and how its soles seemed to lean.
On a level floor they do not, so there this is what the attitude sensor and the joints' zeros
are wrong by.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

STEPS = np.dtype(
    [("time", "<f8"), ("moved", "<f8", 4), ("mode", "<i4"), ("map_age", "<f4"),
     ("command", "<f4", 3), ("quat", "<f4", 4), ("gyro", "<f4", 3), ("q", "<f4", 29),
     ("dq", "<f4", 29), ("tau", "<f4", 29), ("target", "<f4", 29), ("loads", "<f4", 2),
     ("lookups", "<f4", (4, 2)), ("hottest", "<f4"), ("late", "<f4")]
)  # fmt: skip
"""One record per policy step; the names are explained in controller/main.cpp and brain.hpp."""
RAW = np.dtype(
    [("time", "<f8"), ("quat", "<f4", 4), ("gyro", "<f4", 3), ("accel", "<f4", 3), ("q", "<f4", 29),
     ("dq", "<f4", 29), ("tau", "<f4", 29), ("tick", "<u4")]
)  # fmt: skip
"""One record per message of the robot, 500 a second (``np.fromfile(LOG.raw, RAW)``)."""
MAPS = np.dtype(
    [("magic", "<u4"), ("resets", "<u4"), ("time", "<f8"), ("values", "<f4", (4, 60, 40))]
)
LIMP, STAND, WALK = 0, 1, 2
UNLOADED, LOADED = 30.0, 100.0
"""A foot has landed when its load (N) has gone from below the first to above the second."""
SHORTEST_STAND = 2.0


def read(log: str | Path) -> tuple[np.ndarray, np.ndarray]:
    base = Path(log).with_suffix("")
    return np.fromfile(base.with_suffix(".steps"), STEPS), np.fromfile(
        base.with_suffix(".maps"), MAPS
    )


def walks(steps: np.ndarray) -> list[np.ndarray]:
    """The stretches in which the policy walked at a command, half a second or longer."""
    moving = (steps["mode"] == WALK) & np.any(steps["command"][:, :2] != 0, axis=1)
    return _stretches(steps, moving, 0.5)


def stands(steps: np.ndarray) -> list[np.ndarray]:
    """The stretches in which the robot was told to stand and was not hanging on a crane."""
    still = (steps["mode"] != LIMP) & np.all(steps["command"] == 0, axis=1)
    return _stretches(steps, still & (steps["loads"].sum(1) > LOADED), SHORTEST_STAND)


def _stretches(steps: np.ndarray, which: np.ndarray, seconds: float) -> list[np.ndarray]:
    edges = np.flatnonzero(np.diff(np.r_[False, which, False].astype(int)))
    return [steps[a:b] for a, b in zip(edges[::2], edges[1::2]) if b - a >= 50 * seconds]


def feet(step: np.ndarray, robot: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Both feet: place from the pelvis and attitude, along the axes of ``moved``."""
    rot, out = _matrix(step["quat"]), []
    # From the heading of the IMU to that of ``moved``.
    yaw = step["moved"][2] - np.arctan2(rot[1, 0], rot[0, 0])
    rot = _matrix([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]) @ rot
    for links in robot["legs"]:
        at, way = np.zeros(3), np.eye(3)
        for link in links:
            at, half = at + way @ link["pos"], 0.5 * step["q"][link["joint"]]
            joint = np.r_[np.cos(half), np.sin(half) * np.array(link["axis"])]
            way = way @ _matrix(link["quat"]) @ _matrix(joint)
        out.append((rot @ at, rot @ way))
    return out


def soles(steps: np.ndarray, robot: dict) -> np.ndarray:
    """Centres of both soles (t, 2, 2) in the frame of ``moved``."""
    middle = np.mean(robot["sole_corners"], 0)
    return np.array(
        [[s["moved"][:2] + (at + way @ middle)[:2] for at, way in feet(s, robot)] for s in steps]
    )


def leans(steps: np.ndarray, robot: dict) -> np.ndarray:
    """How far (deg) the left and the right sole seem to lean ahead and to the left (2, 2).

    A mean over the moments in which both feet carry the robot.
    """
    out = [np.full((2, 2), np.nan)]
    for s in steps[np.all(steps["loads"] > LOADED, axis=1)][::10]:
        c, d = np.cos(s["moved"][2]), np.sin(s["moved"][2])
        ups = [way[:, 2] for _, way in feet(s, robot)]
        out.append([(c * u[0] + d * u[1], c * u[1] - d * u[0]) for u in ups])
    return np.degrees(np.mean(out[1:] or out, 0))


def footsteps(steps: np.ndarray, maps: np.ndarray, robot: dict) -> np.ndarray:
    """Probability of holding at every place where a foot landed, by the last map before it."""
    at, box, out = soles(steps, robot), robot["map"], []
    for f in range(2):
        free = False
        for t, load in enumerate(steps["loads"][:, f]):
            free = free or load < UNLOADED
            if not free or load < LOADED:
                continue
            free = False
            seen = np.searchsorted(maps["time"], steps["time"][t]) - 1
            if seen < 0 or steps["time"][t] - maps["time"][seen] > 0.3:
                continue
            when = maps["time"][seen]
            x, y, turn = (np.interp(when, steps["time"], steps["moved"][:, k]) for k in range(3))
            c, s, d = np.cos(turn), np.sin(turn), at[t, f] - [x, y]
            i = int((c * d[0] + s * d[1] - box["x0"]) / box["res"])
            j = int((c * d[1] - s * d[0] - box["y0"]) / box["res"])
            if 0 <= i < box["shape"][0] and 0 <= j < box["shape"][1]:
                out.append(maps["values"][seen, 3, i, j])
    return np.array(out)


def summary(steps: np.ndarray, maps: np.ndarray, robot: dict) -> str:
    lines = []
    for w in walks(steps):
        t = w["time"] - w["time"][0]
        ahead = np.linalg.norm(w["moved"][-1, :2] - w["moved"][0, :2])
        up = [_matrix(q)[2, 2] for q in w["quat"]]
        after = steps[np.searchsorted(steps["time"], w["time"][-1], "right") :][:25]
        holds = footsteps(w, maps, robot)
        lines.append(
            f"{t[-1]:5.1f} s  {ahead:5.2f} m at {ahead / max(t[-1], 1e-6):.2f} m/s, "
            f"rise {w['moved'][-1, 3] - w['moved'][0, 3]:+.2f} m, "
            f"tilt up to {np.degrees(np.arccos(np.clip(np.min(up), -1, 1))):.0f} deg, "
            f"torque up to {np.abs(w['tau']).max():.0f} Nm, "
            f"map up to {1e3 * w['map_age'].max():.0f} ms old"
            + (f"; {(holds >= 0.5).sum()} of {len(holds)} footsteps where the map said >= 0.5, "
               f"median {np.median(holds):.2f}" if len(holds) else "")
            + ("  -> WENT LIMP" if (after["mode"] == LIMP).any() else "")
        )  # fmt: skip
    for s in stands(steps):
        gone = np.linalg.norm(s["moved"][-1, :2] - s["moved"][0, :2])
        (a, b), (c, d) = leans(s, robot)
        lines.append(
            f"stood {s['time'][-1] - s['time'][0]:5.1f} s and moved {gone:.2f} m; soles seem to lean "
            f"(ahead, left): left foot {a:+.1f}, {b:+.1f} deg, right foot {c:+.1f}, {d:+.1f} deg"
        )
    return "\n".join(lines) or "no walk in this log"


def _matrix(quat) -> np.ndarray:
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = quat
    return np.array(
        [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    )  # fmt: skip


if __name__ == "__main__":
    constants = json.loads((Path(sys.argv[1]) / "robot.json").read_text())
    for name in sys.argv[2:]:
        print(name)
        print(summary(*read(name), constants))
