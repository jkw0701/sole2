"""The robot in ordinary MuJoCo with the raw data of its LiDAR and depth camera.

Stands in for the real robot when its own code is checked. Physics is MuJoCo's, not MuJoCo
Warp's. Rays start from where each sensor is at that moment, and hit the terrain or the CAD
shapes of the robot, not the capsules that training and the self filter use.
"""

from __future__ import annotations

import math
from importlib.resources import files

import mujoco
import numpy as np
import torch
import warp as wp

from sole2 import terrain
from sole2.heightgrid import HeightGrid
from sole2.odometry import CORNERS
from sole2.robot import robot_cfg
from sole2.sensors import IMAGE_H, IMAGE_W, RAYS, Ground, ray_ground

DT = 0.002
RAYS_EVERY, SWEEP_EVERY = 5, 50
"""Simulation steps between two bunches of LiDAR rays and between two sweeps."""

BODY_GROUP, HEAD_GROUP = 2, 5
BEAM = 0.004
"""Half the width of a LiDAR beam (rad)."""


def tile_heights(tiles: terrain.TileSet, row: int, column: int) -> np.ndarray:
    """The heights of one tile of a set."""
    centre = tiles.centres[row, column]
    x = int(round((centre[0] - tiles.x0) / terrain.CELL)) - terrain.N // 2
    y = int(round((centre[1] - tiles.y0) / terrain.CELL)) - terrain.N // 2
    return tiles.heights[max(x, 0) : x + terrain.N, max(y, 0) : y + terrain.N]


def build(heights: np.ndarray, centre, friction: float = 1.0) -> mujoco.MjModel:
    """The G1 of mjlab on one tile."""
    spec = robot_cfg().build().spec
    low, high = float(heights.min()), float(heights.max())
    span, n = max(high - low, 1e-3), heights.shape[0]
    half = 0.5 * (n - 1) * terrain.CELL
    spec.add_hfield(name="tile", nrow=n, ncol=n, size=[half, half, span, 0.2],
                    userdata=((heights.T - low) / span).flatten())  # fmt: skip
    spec.worldbody.add_geom(name="tile", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="tile",
                            pos=[centre[0], centre[1], low], contype=1, conaffinity=1)  # fmt: skip
    for geom in spec.geoms:  # the LiDAR looks out of the head's shell
        if geom.meshname.endswith("head_link"):
            geom.group = HEAD_GROUP
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    model = spec.compile()
    for g in range(model.ngeom):
        if "_foot" in model.geom(g).name:
            model.geom_friction[g, 0] = friction
            # A hard floor, unlike in training: feet sink in by less than a millimetre. MuJoCo
            # makes a heightfield of separate columns, and a toe that sinks deeper gets caught
            # on their sides.
            model.geom_solref[g] = (2.5 * DT, 1.0)
    return model


class Footing:
    """Notices when a foot stands in a pit: half a metre below where the other one stood when it
    landed.

    A robot that drops into a pit may stay upright and even walk on down there. It has fallen all
    the same, by the rule of training (``Walk._judge_walk``). Here the rule goes by where the
    soles are, not by contacts, so that it holds for every physics engine.
    """

    def __init__(self, model: mujoco.MjModel, grid: HeightGrid):
        low, high = np.min(CORNERS, 0), np.max(CORNERS, 0)
        self.points = low + (high - low) * [(x, y, 0) for x in (0, 0.5, 1) for y in (0, 0.5, 1)]
        self.grid = grid
        self.feet = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.level: np.ndarray | None = None

    def sunk(self, data: mujoco.MjData) -> bool:
        """To be asked at every policy step."""
        turn = data.xmat[self.feet].reshape(2, 3, 3).transpose(0, 2, 1)
        points = data.xpos[self.feet][:, None] + self.points @ turn
        ground = self.grid.sample(torch.tensor(points[..., :2], dtype=torch.float32)).numpy()
        sole = points[:, 4, 2]
        if self.level is None:
            self.level, self.other, self.air = sole, sole[::-1], np.zeros(2)
        # A foot on the edge of a step stands, too, wherever its middle is.
        on = np.abs(points[..., 2] - ground).min(1) < 0.03
        self.other = np.where(on & (self.air >= 2), self.level[::-1], self.other)
        self.level = np.where(on, sole, self.level)
        self.air = np.where(on, 0, self.air + 1)
        return bool((on & (sole < self.other - 0.5)).any())


@wp.kernel(enable_backward=False)
def _cast_ground(
    ground: Ground, start: wp.vec3, rays: wp.array(dtype=wp.vec3), far: wp.array(dtype=wp.float32)
):
    far[wp.tid()] = ray_ground(ground, start, rays[wp.tid()], 8.0)


class Eyes:
    """The LiDAR and the depth camera; ``grid`` is the terrain, on the CPU."""

    def __init__(
        self, model: mujoco.MjModel, grid: HeightGrid, robot: dict, rng=None, mixing: float = 0.0
    ):
        """``mixing``: how often a beam that lights two surfaces returns a point between them."""
        self.model, self.rng, self.mixing = model, rng or np.random.default_rng(0), mixing
        self.grid = grid
        self.torso, self.pelvis = model.body("torso_link").id, model.body("pelvis").id
        self.ground = Ground()
        self.ground.heights, self.ground.block_max = grid.wp_heights, grid.wp_block_max
        self.ground.x0, self.ground.y0, self.ground.cell = grid.x0, grid.y0, grid.cell
        with np.load(str(files("sole2") / "assets" / "mid360.npz")) as f:
            az, ze = np.radians(f["azimuth"]), np.radians(f["zenith"])
        self.pattern = np.stack([np.sin(ze) * np.cos(az), np.sin(ze) * np.sin(az), np.cos(ze)], -1)
        self.mounts = {}
        for k in ("lidar_mount", "camera_mount"):
            quat, rot = np.zeros(4), np.zeros(9)
            mujoco.mju_euler2Quat(quat, np.array(robot[k][1]), "XYZ")
            mujoco.mju_quat2Mat(rot, quat)
            self.mounts[k] = (np.array(robot[k][0]), rot.reshape(3, 3))
        y = np.tan(0.5 * robot["camera_fov"][0]) * (1 - 2 * (np.arange(IMAGE_W) + 0.5) / IMAGE_W)
        z = np.tan(0.5 * robot["camera_fov"][1]) * (1 - 2 * (np.arange(IMAGE_H) + 0.5) / IMAGE_H)
        rays = np.stack([np.ones((IMAGE_H, IMAGE_W)), *np.meshgrid(y, z)], -1).reshape(-1, 3)
        self.depth_scale = np.linalg.norm(rays, axis=1)
        self.rays = rays / self.depth_scale[:, None]
        self.groups = np.zeros(6, dtype=np.uint8)
        self.groups[BODY_GROUP] = 1
        self.reset()

    def reset(self) -> None:
        self.next = int(self.rng.integers(len(self.pattern)))
        self.cloud: list[np.ndarray] = []
        self.when: list[np.ndarray] = []

    def cast(self, data: mujoco.MjData, mount: str, rays: np.ndarray):
        """Distance along each unit ray of a sensor (0: nothing) and whether it hit the robot."""
        pos, rot = self.mounts[mount]
        body = data.xmat[self.torso].reshape(3, 3)
        start = data.xpos[self.torso] + body @ pos
        world = rays @ (body @ rot).T
        n = len(rays)
        hit, far = np.zeros(n, dtype=np.int32), np.zeros(n)
        mujoco.mj_multiRay(self.model, data, start, world.reshape(-1), self.groups,
                           0, -1, hit, far, None, n, 3.0)  # fmt: skip
        ground = wp.zeros(n, dtype=wp.float32, device="cpu")
        aim = wp.array(world.astype(np.float32), dtype=wp.vec3, device="cpu")
        wp.launch(_cast_ground, n, [self.ground, wp.vec3(*start), aim, ground], device="cpu")
        ground = ground.numpy()
        own = (far >= 0) & (far < ground)
        far = np.where(own, far, ground)
        return np.where(far < 100, far, 0.0), own

    def lidar(self, data: mujoco.MjData, time: float, rays: int) -> None:
        """The next ``rays`` rays of the scan pattern from where the robot is now."""
        pick = (self.next + np.arange(rays)) % len(self.pattern)
        self.next = (self.next + rays) % len(self.pattern)
        far, _ = self.cast(data, "lidar_mount", self.pattern[pick])
        if self.mixing:
            aside = self.pattern[pick] + BEAM * self.rng.normal(size=(rays, 3))
            other, _ = self.cast(
                data, "lidar_mount", aside / np.linalg.norm(aside, axis=1)[:, None]
            )
            both = (far > 0) & (other > 0) & (np.abs(other - far) > 0.05)
            both &= self.rng.uniform(size=rays) < self.mixing
            far = np.where(both, far + self.rng.uniform(size=rays) * (other - far), far)
        seen = (far > 0) & (self.rng.uniform(size=rays) > 0.05)
        far = np.where(seen, far + self.rng.normal(0, 0.02, rays), 0.0)
        self.cloud.append(self.pattern[pick] * far[:, None])
        self.when.append(np.full(rays, time))

    def sweep(self) -> tuple[np.ndarray, np.ndarray]:
        """Points in the LiDAR's frame since the last sweep, and their times."""
        out = np.concatenate(self.cloud), np.concatenate(self.when)
        self.cloud, self.when = [], []
        return out

    def depth(self, data: mujoco.MjData) -> np.ndarray:
        """Distance (40, 64) along the camera's axis for each of its rays, 0 where unknown."""
        z = self.cast(data, "camera_mount", self.rays)[0] / self.depth_scale
        z += 0.1 * z**2 / (447 * 0.05) * self.rng.normal(size=len(z))
        return np.where((z > 0.28) & (z < 3.0), z, 0.0).reshape(IMAGE_H, IMAGE_W)

    def step(self, data: mujoco.MjData, k: int) -> None:
        """Cast the LiDAR rays that are due at simulation step ``k``."""
        if k == 0:
            self.lidar(data, 0.0, RAYS)
        elif k % RAYS_EVERY == 0:
            self.lidar(data, k * DT, RAYS * RAYS_EVERY // SWEEP_EVERY)

    def pose(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
        """Pelvis position and heading."""
        x = data.xmat[self.pelvis].reshape(3, 3)[:, 0]
        return data.xpos[self.pelvis].copy(), math.atan2(x[1], x[0])
