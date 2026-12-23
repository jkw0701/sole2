"""Simulated MID-360 LiDAR and D435i depth camera on the G1's head (paper, Sec. F).

Both sensors cast rays into the height grid. Their points are counted into the voxels
that the encoder reads: 80 x 80 cells of 4 cm around the robot and 40 bins of 5 cm in
height, in a frame that is level, turned with the robot's heading, centred under its
pelvis and starts at the stance level (pelvis height minus 0.76 m).

Mounts come from Unitree's G1 description (g1_29dof_rev_1_0.urdf). The scan pattern is
Livox's own (livox_laser_simulation, mid360.csv): 800 000 rays, 4 s at 200 kHz. The
paper gives the kinds of errors and some of their sizes; the other sizes are chosen here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

from sole2.heightgrid import BLOCK, HeightGrid

VOXEL_X0, VOXEL_Y0, VOXEL_Z0 = -2.28, -1.6, -1.2
VOXEL_NX, VOXEL_NY, VOXEL_NZ = 112, 80, 40
VOXEL_XY, VOXEL_Z = 0.04, 0.05
"""The grid around the robot. The LiDAR looks at most 52 degrees down from the head, so ground
closer than 1 m is seen by the camera alone, in front. Whoever walks back has to have seen it
from farther away: the first grid ended 1 m behind the robot, and it walked into the unknown."""
REACH = 2.9
"""Rays end this far from the sensor horizontally; all voxels are closer."""

RAYS = 20_000
"""LiDAR rays per 0.1 s sweep."""
BEAM = 0.004
"""Half the width of a LiDAR beam (rad)."""
MARGIN = 0.08
"""The robot drops points this close (m) to its body, see deploy/mapper.py."""
IMAGE_H, IMAGE_W = 40, 64
FOV_W, FOV_H = math.radians(87.0), math.radians(58.0)

LIDAR_MOUNT = ((0.0002835, 0.00003, 0.428434), (math.pi, 0.05112069, 0.0))
CAMERA_MOUNT = ((0.0576235, 0.01753, 0.42987), (0.0, 0.83077672, 0.0))
"""Position and roll, pitch, yaw in the torso frame."""

EXTRA_CAPSULES = (
    ("torso_link", (0.0, -0.13, 0.26), (0.0, 0.13, 0.26), 0.07),
    ("torso_link", (0.01, -0.07, 0.15), (0.01, 0.07, 0.15), 0.10),
    ("left_ankle_roll_link", (-0.04, 0.0, -0.02), (0.12, 0.0, -0.02), 0.035),
    ("right_ankle_roll_link", (-0.04, 0.0, -0.02), (0.12, 0.0, -0.02), 0.035),
)
"""Shoulders, chest and feet, which mjlab's collision model lacks or splits up; chosen here."""


def body_capsules(model: mujoco.MjModel, prefix: str = ""):
    """The robot's shape as capsules: body names, both ends in the body's frame, radii."""
    names, ends_a, ends_b, radii = [], [], [], []
    for g in range(model.ngeom):
        name = model.geom(g).name.removeprefix(prefix)
        # The LiDAR sits inside the head, whose shell it looks out of.
        if not name.endswith("_collision") or "_foot" in name or name == "head_collision":
            continue
        capsule = model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
        axis = np.zeros(9)
        mujoco.mju_quat2Mat(axis, model.geom_quat[g])
        half = axis.reshape(3, 3)[:, 2] * (model.geom_size[g][1] if capsule else 0.0)
        names.append(model.body(model.geom_bodyid[g]).name.removeprefix(prefix))
        ends_a.append(model.geom_pos[g] - half)
        ends_b.append(model.geom_pos[g] + half)
        radii.append(model.geom_size[g][0])
    for name, a, b, r in EXTRA_CAPSULES:
        names.append(name)
        ends_a.append(np.array(a))
        ends_b.append(np.array(b))
        radii.append(r)
    return names, *(np.array(x, dtype=np.float32) for x in (ends_a, ends_b, radii))


def rpy_quat(rpy) -> tuple[float, float, float, float]:
    """Roll, pitch, yaw to a quaternion (x, y, z, w)."""
    r, p, y = (0.5 * a for a in rpy)
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return (
        sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy,
    )  # fmt: skip


@wp.struct
class Ground:
    heights: wp.array2d(dtype=wp.float32)
    block_max: wp.array2d(dtype=wp.float32)
    x0: wp.float32
    y0: wp.float32
    cell: wp.float32


@wp.func
def surface(g: Ground, u: float, v: float) -> float:
    i = wp.clamp(int(wp.floor(u)), 0, g.heights.shape[0] - 2)
    j = wp.clamp(int(wp.floor(v)), 0, g.heights.shape[1] - 2)
    fu, fv = u - float(i), v - float(j)
    h00, h11 = g.heights[i, j], g.heights[i + 1, j + 1]
    if fu >= fv:
        h10 = g.heights[i + 1, j]
        return h00 + fu * (h10 - h00) + fv * (h11 - h10)
    h01 = g.heights[i, j + 1]
    return h00 + fv * (h01 - h00) + fu * (h11 - h01)


@wp.func
def next_line(p: float, d: float, size: float) -> float:
    """Time until coordinate ``p`` moving at ``d`` crosses the next multiple of ``size``."""
    k = p / size
    if d > 0.0:
        return ((wp.floor(k) + 1.0) * size - p) / d
    return ((wp.ceil(k) - 1.0) * size - p) / d


@wp.func
def ray_ground(g: Ground, o: wp.vec3, d: wp.vec3, reach: float) -> float:
    """Distance at which the ray meets the ground, or 1e6."""
    dx = d[0] / g.cell
    dy = d[1] / g.cell
    if wp.abs(dx) < 1.0e-4:
        dx = 1.0e-4
    if wp.abs(dy) < 1.0e-4:
        dy = 1.0e-4
    px, py = (o[0] - g.x0) / g.cell, (o[1] - g.y0) / g.cell
    across = wp.sqrt(d[0] * d[0] + d[1] * d[1])
    t = float(0.0)
    above = float(o[2] - surface(g, px, py))
    if above <= 0.0:
        return 1.0e6
    for _ in range(160):
        if across * t > reach or t > 6.0:
            return 1.0e6
        # A small step forward keeps the point inside the next cell.
        u, v = px + dx * (t + 1.0e-5), py + dy * (t + 1.0e-5)
        bi = wp.clamp(int(u) // BLOCK, 0, g.block_max.shape[0] - 1)
        bj = wp.clamp(int(v) // BLOCK, 0, g.block_max.shape[1] - 1)
        leave = t + 1.0e-5 + wp.min(next_line(u, dx, float(BLOCK)), next_line(v, dy, float(BLOCK)))
        if o[2] + d[2] * wp.where(d[2] < 0.0, leave, t) > g.block_max[bi, bj]:
            t = leave
            above = o[2] + d[2] * t - surface(g, px + dx * t, py + dy * t)
            continue
        cross = t + 1.0e-5 + wp.min(next_line(u, dx, 1.0), next_line(v, dy, 1.0))
        below = o[2] + d[2] * cross - surface(g, px + dx * cross, py + dy * cross)
        if below <= 0.0:
            return t + (cross - t) * wp.max(above, 0.0) / (wp.max(above, 0.0) - below + 1.0e-9)
        t, above = cross, below
    return 1.0e6


@wp.func
def ray_capsule(o: wp.vec3, d: wp.vec3, a: wp.vec3, b: wp.vec3, r: float) -> float:
    """Distance at which the ray passes within ``r`` of the segment, about, or 1e6."""
    ab, ao = b - a, o - a
    e, f = wp.dot(ab, ab), wp.dot(ab, d)
    c, h = wp.dot(d, ao), wp.dot(ab, ao)
    den = e - f * f
    s = float(0.0)
    if den > 1.0e-8:
        s = wp.clamp((h - f * c) / den, 0.0, 1.0)
    t = wp.max(f * s - c, 0.0)
    if e > 1.0e-8:
        s = wp.clamp((f * t + h) / e, 0.0, 1.0)
        t = wp.max(f * s - c, 0.0)
    gap = ao + d * t - ab * s
    inside = r * r - wp.dot(gap, gap)
    if inside <= 0.0:
        return 1.0e6
    return wp.max(t - wp.sqrt(inside), 0.0)


@wp.struct
class Scan:
    """What one batch of sweeps needs; arrays have one entry per sweep."""

    start: wp.array(dtype=wp.transform)  # torso in the world when the sweep starts
    end: wp.array(dtype=wp.transform)  # and when it ends
    pelvis: wp.array(dtype=wp.vec3)  # at the end
    yaw: wp.array(dtype=wp.float32)
    level: wp.array(dtype=wp.quat)  # attitude error of the IMU, in the level frame
    cap_a: wp.array2d(dtype=wp.vec3)  # body capsules in the torso frame at the end
    cap_b: wp.array2d(dtype=wp.vec3)
    cap_r: wp.array(dtype=wp.float32)
    standing: wp.float32


@wp.func
def ray_body(s: Scan, n: int, o: wp.vec3, d: wp.vec3) -> float:
    """Distance at which a ray given in the torso frame meets the robot's body, or 1e6."""
    r = float(1.0e6)
    for c in range(s.cap_r.shape[0]):
        r = wp.min(r, ray_capsule(o, d, s.cap_a[n, c], s.cap_b[n, c], s.cap_r[c]))
    return r


@wp.func
def own(s: Scan, n: int, p: wp.vec3, margin: float) -> bool:
    """Whether the robot takes a point of its torso frame for one on its body (deploy/mapper.py)."""
    for c in range(s.cap_r.shape[0]):
        ab, ap = s.cap_b[n, c] - s.cap_a[n, c], p - s.cap_a[n, c]
        f = wp.clamp(wp.dot(ap, ab) / wp.max(wp.dot(ab, ab), 1.0e-9), 0.0, 1.0)
        if wp.length(ap - ab * f) < s.cap_r[c] + margin:
            return True
    return False


@wp.func
def to_level(s: Scan, n: int, p: wp.vec3) -> wp.vec3:
    """World offset from the pelvis to the encoder's frame, as the robot believes it."""
    turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -s.yaw[n])
    q = wp.quat_rotate(s.level[n], wp.quat_rotate(turn, p))
    return wp.vec3(q[0], q[1], q[2] + s.standing)


@wp.func
def count(p: wp.vec3, n: int, voxels: wp.array4d(dtype=wp.float32)) -> None:
    i = int(wp.floor((p[0] - VOXEL_X0) / VOXEL_XY))
    j = int(wp.floor((p[1] - VOXEL_Y0) / VOXEL_XY))
    k = int(wp.floor((p[2] - VOXEL_Z0) / VOXEL_Z))
    if i >= 0 and i < VOXEL_NX and j >= 0 and j < VOXEL_NY and k >= 0 and k < VOXEL_NZ:
        wp.atomic_add(voxels, n, k, i, j, 1.0)


@wp.kernel
def lidar(
    g: Ground,
    s: Scan,
    mount: wp.array(dtype=wp.transform),
    nominal: wp.transform,
    pattern: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=wp.int32),
    sigma: wp.array(dtype=wp.float32),
    drop: wp.array(dtype=wp.float32),
    mixing: wp.array(dtype=wp.float32),
    margin: wp.array(dtype=wp.float32),
    seed: int,
    voxels: wp.array4d(dtype=wp.float32),
    points: wp.array2d(dtype=wp.vec3),
):
    n, k = wp.tid()
    d = pattern[(offset[n] + k) % pattern.shape[0]]
    m = mount[n]
    o_t, d_t = wp.transform_get_translation(m), wp.quat_rotate(wp.transform_get_rotation(m), d)
    f = float(k) / float(RAYS)
    a, b = s.start[n], s.end[n]
    q = wp.normalize(
        wp.transform_get_rotation(a) * (1.0 - f)
        + wp.transform_get_rotation(b)
        * wp.where(wp.dot(wp.transform_get_rotation(a), wp.transform_get_rotation(b)) < 0.0, -f, f)
    )
    p = wp.transform_get_translation(a) * (1.0 - f) + wp.transform_get_translation(b) * f
    o, w = p + wp.quat_rotate(q, o_t), wp.quat_rotate(q, d_t)
    ground, body = ray_ground(g, o, w, REACH), ray_body(s, n, o_t, d_t)
    r, graze = wp.min(ground, body), 0.2
    rng = wp.rand_init(seed, n * RAYS + k)
    if r > 1.0e5 or wp.randf(rng) < drop[n]:
        return
    if body < ground:
        graze = 0.0
    # A beam that lights two surfaces, such as a shin and the ground, returns a point between.
    if wp.randf(rng) < mixing[n]:
        side = wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng))
        d2 = wp.normalize(d_t + BEAM * side)
        r2 = wp.min(ray_ground(g, o, wp.quat_rotate(q, d2), REACH), ray_body(s, n, o_t, d2))
        gap = r2 - r
        if r2 < 1.0e5 and wp.abs(gap) > 0.05:
            r, graze = r + wp.randf(rng) * gap, 0.0
    # Rays that graze a surface often return nothing.
    hit = o + w * r
    u, v = (hit[0] - g.x0) / g.cell, (hit[1] - g.y0) / g.cell
    slope_x = (surface(g, u + 1.0, v) - surface(g, u - 1.0, v)) / (2.0 * g.cell)
    slope_y = (surface(g, u, v + 1.0) - surface(g, u, v - 1.0)) / (2.0 * g.cell)
    facing = -wp.dot(wp.normalize(wp.vec3(-slope_x, -slope_y, 1.0)), w)
    if graze > 0.0 and wp.randf(rng) * graze > facing:
        return
    r = r + sigma[n] * wp.randn(rng)
    # The robot knows the sweep's rotation from its gyroscope but not its travel.
    seen = wp.transform_point(nominal, d * r)
    if own(s, n, seen, margin[n]):
        return
    at = wp.transform_get_translation(b) - s.pelvis[n] + wp.quat_rotate(q, seen)
    x = to_level(s, n, at)
    count(x, n, voxels)
    if points.shape[0] > 0:
        points[n, k] = x


@wp.kernel
def depth(
    g: Ground,
    s: Scan,
    mount: wp.array(dtype=wp.transform),
    rays: wp.array(dtype=wp.vec3),
    out: wp.array2d(dtype=wp.float32),
):
    n, k = wp.tid()
    m = mount[n]
    o_t, d = wp.transform_get_translation(m), wp.normalize(rays[k])
    d_t = wp.quat_rotate(wp.transform_get_rotation(m), d)
    b = s.end[n]
    r = ray_ground(g, wp.transform_point(b, o_t), wp.transform_vector(b, d_t), REACH)
    if ray_body(s, n, o_t, d_t) < r:
        r = 1.0e6
    out[n, k] = r * d[0]  # along the optical axis


@wp.kernel
def count_depth(
    s: Scan,
    late: wp.array(dtype=wp.transform),
    nominal: wp.transform,
    rays: wp.array(dtype=wp.vec3),
    z: wp.array2d(dtype=wp.float32),
    voxels: wp.array4d(dtype=wp.float32),
    points: wp.array2d(dtype=wp.vec3),
):
    n, k = wp.tid()
    if z[n, k] <= 0.0:
        return
    at = wp.transform_point(late[n], wp.transform_point(nominal, rays[k] * z[n, k])) - s.pelvis[n]
    x = to_level(s, n, at)
    count(x, n, voxels)
    if points.shape[0] > 0:
        points[n, k] = x


@dataclass
class Poses:
    """Where the robot was during a batch of sweeps; quaternions are (w, x, y, z)."""

    torso_start: torch.Tensor  # (n, 7)
    torso: torch.Tensor  # (n, 7) at the end
    pelvis: torch.Tensor  # (n, 3)
    yaw: torch.Tensor  # (n,) heading
    cap_a: torch.Tensor  # (n, c, 3) body capsules in the world, at the end
    cap_b: torch.Tensor
    cap_r: torch.Tensor  # (c,)


class Sensors:
    """Errors that last an episode, and the rendering of sweeps into voxels."""

    def __init__(
        self, grid: HeightGrid, robots: int, standing: float, noisy: bool = True, leaks: float = 0.0
    ):
        """In a share ``leaks`` of the walks the filter for the robot's own body lets points
        through, as it does if the robot wears something that its model lacks."""
        self.grid, self.standing, self.noisy, self.leaks = grid, standing, noisy, leaks
        self.device = grid.device
        self.ground = Ground()
        self.ground.heights, self.ground.block_max = grid.wp_heights, grid.wp_block_max
        self.ground.x0, self.ground.y0, self.ground.cell = grid.x0, grid.y0, grid.cell
        with np.load(str(files("sole2") / "assets" / "mid360.npz")) as f:
            az, ze = np.radians(f["azimuth"]), np.radians(f["zenith"])
        dirs = np.stack([np.sin(ze) * np.cos(az), np.sin(ze) * np.sin(az), np.cos(ze)], -1)
        self.pattern = wp.array(dirs.astype(np.float32), dtype=wp.vec3, device="cuda")
        y = np.tan(0.5 * FOV_W) * (1 - 2 * (np.arange(IMAGE_W) + 0.5) / IMAGE_W)
        z = np.tan(0.5 * FOV_H) * (1 - 2 * (np.arange(IMAGE_H) + 0.5) / IMAGE_H)
        zz, yy = np.meshgrid(z, y, indexing="ij")
        rays = np.stack([np.ones_like(yy), yy, zz], -1).reshape(-1, 3)
        self.image_rays = wp.array(rays.astype(np.float32), dtype=wp.vec3, device="cuda")
        self.lidar_nominal = wp.transform(LIDAR_MOUNT[0], rpy_quat(LIDAR_MOUNT[1]))
        self.camera_nominal = wp.transform(CAMERA_MOUNT[0], rpy_quat(CAMERA_MOUNT[1]))
        self.none = wp.zeros((0, 0), dtype=wp.vec3, device="cuda")
        self.offset = torch.zeros(robots, dtype=torch.int32, device=self.device)
        self.lidar_mount = torch.zeros(robots, 7, device=self.device)
        self.camera_mount = torch.zeros(robots, 7, device=self.device)
        self.sigma, self.drop, self.disparity, self.lag, self.mixing, self.margin = torch.zeros(
            6, robots, device=self.device
        )
        self.tilt = torch.zeros(robots, 2, device=self.device)
        self.old_z = torch.zeros(robots, IMAGE_H * IMAGE_W, device=self.device)
        self.old_torso = torch.zeros(robots, 7, device=self.device)
        self.reset(torch.arange(robots, device=self.device))

    def reset(self, ids: torch.Tensor) -> None:
        """New sensors for robots ``ids``."""
        n, dev = len(ids), self.device
        u = lambda low, high, *shape: low + (high - low) * torch.rand(n, *shape, device=dev)  # noqa: E731
        on = 1.0 if self.noisy else 0.0
        self.offset[ids] = torch.randint(self.pattern.shape[0], (n,), device=dev, dtype=torch.int32)
        for mounts, (pos, rpy) in (
            (self.lidar_mount, LIDAR_MOUNT),
            (self.camera_mount, CAMERA_MOUNT),
        ):
            nominal = torch.tensor(rpy_quat(rpy), device=dev).expand(n, 4)
            p = torch.tensor(pos, device=dev) + on * u(-0.02, 0.02, 3)
            twist = on * math.radians(2.0) * u(-1.0, 1.0, 3)
            mounts[ids] = torch.cat([p, _quat_mul(_small_quat(twist), nominal)], -1)
        self.sigma[ids] = on * u(0.01, 0.03)
        self.drop[ids] = on * u(0.0, 0.10)
        self.mixing[ids] = on * u(0.0, 0.5)
        self.margin[ids] = torch.where(u(0.0, 1.0) < on * self.leaks, u(0.0, 0.05), MARGIN)
        self.disparity[ids] = on * u(0.05, 0.30)
        self.lag[ids] = on * u(0.0, 0.4)
        self.tilt[ids] = on * math.radians(1.0) * u(-1.0, 1.0, 2)
        self.old_z[ids] = 0.0

    def render(self, ids: torch.Tensor, at: Poses, points: bool = False):
        """Voxel counts (n, 40, 80, 80) of one sweep and one depth image of robots ``ids``.

        With ``points`` also the points of both sensors, for pictures and tests.
        """
        n = len(ids)
        scan, start = Scan(), _transforms(at.torso_start)
        scan.start, scan.end = start, _transforms(at.torso)
        scan.pelvis = wp.from_torch(at.pelvis.contiguous(), dtype=wp.vec3)
        scan.yaw = wp.from_torch(at.yaw.contiguous())
        noise = (0.004 * torch.randn(n, 2, device=self.device)) if self.noisy else 0.0
        lean = self.tilt[ids] + noise
        level = _small_quat(torch.cat([lean, torch.zeros(n, 1, device=self.device)], -1))
        scan.level = wp.from_torch(level.contiguous(), dtype=wp.quat)
        a, b = _to_torso(at.cap_a, at.torso), _to_torso(at.cap_b, at.torso)
        scan.cap_a = wp.from_torch(a.contiguous(), dtype=wp.vec3)
        scan.cap_b = wp.from_torch(b.contiguous(), dtype=wp.vec3)
        scan.cap_r = wp.from_torch(at.cap_r)
        scan.standing = self.standing

        counts = torch.zeros(n, VOXEL_NZ, VOXEL_NX, VOXEL_NY, device=self.device)
        voxels = wp.from_torch(counts)
        cloud = wp.zeros((n, RAYS), dtype=wp.vec3, device="cuda") if points else self.none
        seed = int(torch.randint(2**31 - 1, ()))
        wp.launch(
            lidar, dim=(n, RAYS), device="cuda",
            inputs=[
                self.ground, scan, wp.from_torch(self.lidar_mount[ids], dtype=wp.transform),
                self.lidar_nominal, self.pattern, wp.from_torch(self.offset[ids]),
                wp.from_torch(self.sigma[ids]), wp.from_torch(self.drop[ids]),
                wp.from_torch(self.mixing[ids]), wp.from_torch(self.margin[ids]), seed,
            ],
            outputs=[voxels, cloud],
        )  # fmt: skip
        self.offset[ids] = (self.offset[ids] + RAYS) % self.pattern.shape[0]

        image = torch.zeros(n, IMAGE_H * IMAGE_W, device=self.device)
        wp.launch(
            depth, dim=(n, IMAGE_H * IMAGE_W), device="cuda",
            inputs=[self.ground, scan, wp.from_torch(self.camera_mount[ids], dtype=wp.transform), self.image_rays],
            outputs=[wp.from_torch(image)],
        )  # fmt: skip
        # The picture is taken a little before the pose that the robot files it under.
        filed = _between(at.torso_start, at.torso, 1.0 - self.lag[ids])
        if self.noisy:
            image = self._stereo(image, ids)
            stale = (torch.rand(n, 1, device=self.device) < 0.05) & (
                self.old_z[ids].amax(1, keepdim=True) > 0
            )
            image = torch.where(stale, self.old_z[ids], image)
        else:
            image = torch.where(image < 100, image, 0.0)
        self.old_z[ids] = image
        flash = (
            wp.zeros((n, IMAGE_H * IMAGE_W), dtype=wp.vec3, device="cuda") if points else self.none
        )
        wp.launch(
            count_depth, dim=(n, IMAGE_H * IMAGE_W), device="cuda",
            inputs=[scan, _transforms(filed), self.camera_nominal, self.image_rays, wp.from_torch(image)],
            outputs=[voxels, flash],
        )  # fmt: skip
        if points:
            return counts, wp.to_torch(cloud), wp.to_torch(flash)
        return counts

    def _stereo(self, image: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Depth noise of a stereo camera: disparity error, blurred edges and holes."""
        n, dev = len(ids), self.device
        z = image.view(n, 1, IMAGE_H, IMAGE_W)
        seen = z < 100
        z = torch.where(seen, z, 0.0)
        # Matching windows mix the two sides of a depth edge.
        near = -F.max_pool2d(torch.where(seen, -z, -10.0), 3, 1, 1)
        far = F.max_pool2d(z, 3, 1, 1)
        edge = seen & (far - near > 0.08)
        mix = torch.rand_like(z)
        pick = edge & (torch.rand_like(z) < 0.5)
        z = torch.where(pick, near + mix * (far - near), z)
        focal, base = 0.5 * 848 / math.tan(0.5 * FOV_W), 0.05
        error = self.disparity[ids].view(n, 1, 1, 1) * z.square() / (focal * base)
        blotch = F.interpolate(
            torch.randn(n, 1, IMAGE_H // 4, IMAGE_W // 4, device=dev), size=(IMAGE_H, IMAGE_W),
            mode="bilinear",
        )  # fmt: skip
        z = z + error * (0.7 * torch.randn_like(z) + blotch)
        weak = F.interpolate(
            torch.rand(n, 1, 5, 8, device=dev), size=(IMAGE_H, IMAGE_W), mode="nearest"
        )
        hole = (weak < 0.03) | (torch.rand_like(z) < 0.02) | (edge & (torch.rand_like(z) < 0.3))
        keep = seen & ~hole & (z > 0.28) & (z < 3.0)
        return torch.where(keep, z, 0.0).view(n, -1)


# --- Small helpers --------------------------------------------------------------------------


def _transforms(pose: torch.Tensor) -> wp.array:
    """(n, 7) position and (w, x, y, z) quaternion to Warp transforms."""
    return wp.from_torch(
        torch.cat([pose[:, :3], pose[:, 4:], pose[:, 3:4]], -1), dtype=wp.transform
    )


def _small_quat(v: torch.Tensor) -> torch.Tensor:
    """Rotation vectors to quaternions (x, y, z, w), exact to second order."""
    q = torch.cat([0.5 * v, torch.ones_like(v[:, :1])], -1)
    return q / q.norm(dim=-1, keepdim=True)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Product of quaternions (x, y, z, w)."""
    av, aw, bv, bw = a[:, :3], a[:, 3:], b[:, :3], b[:, 3:]
    v = aw * bv + bw * av + torch.linalg.cross(av, bv)
    return torch.cat([v, aw * bw - (av * bv).sum(-1, keepdim=True)], -1)


def _to_torso(points: torch.Tensor, torso: torch.Tensor) -> torch.Tensor:
    """World points (n, c, 3) to the frame of the torso (n, 7)."""
    d = points - torso[:, None, :3]
    w, v = torso[:, None, 3:4], -torso[:, None, 4:].expand_as(d)
    t = 2 * torch.linalg.cross(v, d)
    return d + w * t + torch.linalg.cross(v, t)


def _between(a: torch.Tensor, b: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Pose between ``a`` and ``b`` (n, 7)."""
    f = f[:, None]
    same = torch.where((a[:, 3:] * b[:, 3:]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    q = (1 - f) * same * a[:, 3:] + f * b[:, 3:]
    return torch.cat([(1 - f) * a[:, :3] + f * b[:, :3], q / q.norm(dim=-1, keepdim=True)], -1)
