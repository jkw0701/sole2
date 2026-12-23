"""Contacts between robot points and the height grid, inside MuJoCo Warp.

MuJoCo Warp collides a geom with every heightfield prism under it and keeps at
most 50. On the 2.5 cm terrain this drops contacts and is slow, so the robot's
contacts are computed here. The kernels run in the ``contactfilter`` callback,
right after MuJoCo Warp's own collision pass, and append to the same contact
list, so the solver and the sensors see them as ordinary contacts of the terrain
geom.

The sole is flat. Over a plane, a piecewise linear terrain is highest at a grid
vertex, so the sole can touch the terrain in two ways only: a terrain vertex
under the sole's face, which pushes along the sole's normal, or the sole's rim on
a terrain face, which pushes along the terrain's normal. The rim is rounded with
1 cm spheres. The rest of the body touches the ground through larger spheres.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import warp as wp
from mujoco_warp._src.collision_core import contact_material_params, write_contact
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.types import vec5

from sole2.heightgrid import BLOCK, HeightGrid

wp.set_module_options({"enable_backward": False})

SOLE_RADIUS = 0.01
SOLE_Z = -0.025
"""Centre height of the sole spheres in the ankle-roll frame; the sole is 1 cm lower."""

# Rows along the foot (x) and their half width (y). They follow the axes of the
# seven foot capsules of mjlab's G1, with a row every 2.6 cm.
SOLE_ROWS = (
    (-0.053, 0.010),
    (-0.027, 0.018),
    (0.000, 0.018),
    (0.026, 0.019),
    (0.052, 0.026),
    (0.078, 0.026),
    (0.104, 0.025),
    (0.131, 0.010),
)
SOLE_POINTS = np.array(
    [(x, s * w, SOLE_Z) for x, w in SOLE_ROWS for s in (-1.0, 0.0, 1.0)], dtype=np.float32
)
NUM_SOLE = len(SOLE_POINTS)
RIM_POINTS = SOLE_POINTS[SOLE_POINTS[:, 1] != 0]
NUM_RIM = len(RIM_POINTS)

_ROWS = len(SOLE_ROWS)
_FLAT_MARGIN = 0.005
"""How far the flat face extends beyond the centres of the rim spheres."""
_FACE_DEPTH = 0.03
"""A vertex deeper than this inside the foot is a wall beside it, not ground under it."""

_PENETRATION = 0.03
"""How far below the surface a sphere centre may be and still find its nearest exit."""

_VERTEX = 1000
"""Candidate numbers from here on are terrain vertices, below are rim spheres."""

vec_rim = wp.types.vector(length=NUM_RIM, dtype=float)
mat_rim = wp.types.matrix(shape=(NUM_RIM, 3), dtype=float)
vec_rows = wp.types.vector(length=_ROWS, dtype=float)
vec_slots = wp.types.vector(length=9, dtype=float)
ivec_slots = wp.types.vector(length=9, dtype=int)
_ROW_X = wp.constant(vec_rows(*[x for x, _ in SOLE_ROWS]))
_ROW_W = wp.constant(vec_rows(*[w for _, w in SOLE_ROWS]))


@wp.func
def closest_on_triangle(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
    """Closest point to ``p`` on the triangle (Ericson, Real-Time Collision Detection)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    denom = 1.0 / (va + vb + vc)
    return a + ab * (vb * denom) + ac * (vc * denom)


@wp.func
def surface_height(h: wp.array2d[float], x0: float, y0: float, cell: float, x: float, y: float):
    """Height and upward normal of the collision surface at ``(x, y)``."""
    u = wp.clamp((x - x0) / cell, 0.0, float(h.shape[0] - 1) - 1e-3)
    v = wp.clamp((y - y0) / cell, 0.0, float(h.shape[1] - 1) - 1e-3)
    i = int(u)
    j = int(v)
    u -= float(i)
    v -= float(j)
    h00 = h[i, j]
    h11 = h[i + 1, j + 1]
    if u >= v:
        h10 = h[i + 1, j]
        gx = h10 - h00
        gy = h11 - h10
    else:
        h01 = h[i, j + 1]
        gx = h11 - h01
        gy = h01 - h00
    normal = wp.normalize(wp.vec3(-gx, -gy, cell))
    return h00 + u * gx + v * gy, normal


@wp.func
def sphere_terrain(
    h: wp.array2d[float],
    hmax: wp.array2d[float],
    x0: float,
    y0: float,
    cell: float,
    c: wp.vec3,
    radius: float,
):
    """Signed distance from a sphere to the terrain, the normal and point of contact.

    The last value is true if the sphere met the inside of a face, not an edge or
    vertex. Returns ``(1.0, up, c, True)`` when they are apart.
    """
    up = wp.vec3(0.0, 0.0, 1.0)
    nx = h.shape[0]
    ny = h.shape[1]
    u = (c[0] - x0) / cell
    v = (c[1] - y0) / cell
    if u < 0.0 or v < 0.0 or u >= float(nx - 1) or v >= float(ny - 1):
        return 1.0, up, c, True
    if c[2] - radius > hmax[int(u) / BLOCK, int(v) / BLOCK]:
        return 1.0, up, c, True

    ground, normal = surface_height(h, x0, y0, cell, c[0], c[1])
    inside = c[2] < ground
    reach = radius
    if inside:
        reach = wp.min(_PENETRATION, ground - c[2])

    i0 = wp.max(int(wp.floor(u - reach / cell)), 0)
    i1 = wp.min(int(wp.floor(u + reach / cell)), nx - 2)
    j0 = wp.max(int(wp.floor(v - reach / cell)), 0)
    j1 = wp.min(int(wp.floor(v + reach / cell)), ny - 2)

    # The cell over the centre is always searched, so a deep centre still finds an exit.
    best = float(1.0e6)
    point = c
    face = up
    for i in range(i0, i1 + 1):
        xa = x0 + float(i) * cell
        for j in range(j0, j1 + 1):
            ya = y0 + float(j) * cell
            p00 = wp.vec3(xa, ya, h[i, j])
            p11 = wp.vec3(xa + cell, ya + cell, h[i + 1, j + 1])
            p10 = wp.vec3(xa + cell, ya, h[i + 1, j])
            p01 = wp.vec3(xa, ya + cell, h[i, j + 1])
            q = closest_on_triangle(c, p00, p10, p11)
            d = wp.length_sq(q - c)
            if d < best:
                best = d
                point = q
                face = wp.cross(p10 - p00, p11 - p00)
            q = closest_on_triangle(c, p00, p11, p01)
            d = wp.length_sq(q - c)
            if d < best:
                best = d
                point = q
                face = wp.cross(p11 - p00, p01 - p00)

    gap = wp.sqrt(best)
    if gap > 1.0e-5:
        if inside:
            normal = (point - c) / gap
        else:
            normal = (c - point) / gap
    on_face = wp.dot(normal, wp.normalize(face)) > 0.9999
    if inside:
        return -gap - radius, normal, point, on_face
    return gap - radius, normal, point, on_face


@wp.func
def half_width(x: float) -> float:
    """Half width of the sole's flat face at ``x``; negative beyond heel and toe."""
    if x < _ROW_X[0] - _FLAT_MARGIN or x > _ROW_X[_ROWS - 1] + _FLAT_MARGIN:
        return -1.0
    if x <= _ROW_X[0]:
        return _ROW_W[0] + _FLAT_MARGIN
    for k in range(_ROWS - 1):
        if x <= _ROW_X[k + 1]:
            t = (x - _ROW_X[k]) / (_ROW_X[k + 1] - _ROW_X[k])
            return _ROW_W[k] + t * (_ROW_W[k + 1] - _ROW_W[k]) + _FLAT_MARGIN
    return _ROW_W[_ROWS - 1] + _FLAT_MARGIN


@wp.func
def patch_score(x: float, y: float, a: int) -> float:
    """How far a point of the sole lies out in direction ``a`` of 8."""
    angle = float(a) * wp.pi / 4.0
    return wp.cos(angle) * (x - 0.039) / 0.092 + wp.sin(angle) * y / 0.026


@wp.kernel
def _sole_contacts(
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_friction: wp.array2d[vec5],
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    naconmax: int,
    h: wp.array2d[float],
    hmax: wp.array2d[float],
    x0: float,
    y0: float,
    cell: float,
    terrain_geom: int,
    foot_body: wp.array[int],
    foot_geom: wp.array[int],
    points: wp.array[wp.vec3],
    contact_dist: wp.array[float],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_includemargin: wp.array[float],
    contact_friction: wp.array[vec5],
    contact_solref: wp.array[wp.vec2],
    contact_solreffriction: wp.array[wp.vec2],
    contact_solimp: wp.array[vec5],
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_efc_address: wp.array2d[int],
    contact_worldid: wp.array[int],
    contact_type: wp.array[int],
    contact_geomcollisionid: wp.array[int],
    nacon: wp.array[int],
):
    world, foot = wp.tid()
    body = foot_body[foot]
    origin = xpos[world, body]
    rot = xmat[world, body]
    up = rot @ wp.vec3(0.0, 0.0, 1.0)
    bottom = SOLE_Z - SOLE_RADIUS

    # A sole on the ground needs only the corners of its contact patch: any load the
    # patch can carry, its outermost points can carry too. Slot 8 holds the deepest.
    score = vec_slots()
    chosen = ivec_slots()
    for a in range(9):
        score[a] = -1.0e6
        chosen[a] = -1

    dist = vec_rim()
    pos = mat_rim()
    nor = mat_rim()
    for k in range(NUM_RIM):
        c = origin + rot @ points[k]
        d, n, p, on_face = sphere_terrain(h, hmax, x0, y0, cell, c, SOLE_RADIUS)
        if d >= 0.0:
            continue
        local = wp.transpose(rot) @ (p - origin)
        if not on_face and wp.abs(local[1]) <= half_width(local[0]) and local[2] < SOLE_Z:
            # An edge under the flat face pushes along the sole's normal.
            d = bottom - local[2]
            n = up
            if d >= 0.0:
                continue
            p = p + 0.5 * d * up
        else:
            p = c - n * (SOLE_RADIUS + 0.5 * d)
        dist[k] = d
        for a in range(3):
            pos[k, a] = p[a]
            nor[k, a] = n[a]
        for a in range(8):
            reach = patch_score(points[k][0], points[k][1], a)
            if reach > score[a]:
                score[a] = reach
                chosen[a] = k
        if -d > score[8]:
            score[8] = -d
            chosen[8] = k

    mid = origin + rot @ wp.vec3(0.039, 0.0, bottom)
    ex = wp.abs(rot[0, 0]) * 0.098 + wp.abs(rot[0, 1]) * 0.032
    ey = wp.abs(rot[1, 0]) * 0.098 + wp.abs(rot[1, 1]) * 0.032
    i0 = wp.max(int(wp.ceil((mid[0] - ex - x0) / cell)), 0)
    i1 = wp.min(int(wp.floor((mid[0] + ex - x0) / cell)), h.shape[0] - 1)
    j0 = wp.max(int(wp.ceil((mid[1] - ey - y0) / cell)), 0)
    j1 = wp.min(int(wp.floor((mid[1] + ey - y0) / cell)), h.shape[1] - 1)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            v = wp.vec3(x0 + float(i) * cell, y0 + float(j) * cell, h[i, j])
            local = wp.transpose(rot) @ (v - origin)
            depth = local[2] - bottom
            if depth <= 0.0 or depth > _FACE_DEPTH:
                continue
            if wp.abs(local[1]) > half_width(local[0]):
                continue
            number = _VERTEX + (i - i0) * 32 + (j - j0)
            for a in range(8):
                reach = patch_score(local[0], local[1], a)
                if reach > score[a]:
                    score[a] = reach
                    chosen[a] = number
            if depth > score[8]:
                score[8] = depth
                chosen[8] = number
    if chosen[8] < 0:
        return

    geoms = wp.vec2i(terrain_geom, foot_geom[foot])
    condim, friction, solref, solreffriction, solimp = contact_material_params(
        geom_condim, geom_priority, geom_solmix, geom_solref, geom_solimp, geom_friction,
        pair_dim, pair_solref, pair_solreffriction, pair_solimp, pair_friction,
        geoms, -1, world,
    )  # fmt: skip
    count = int(0)
    for a in range(9):
        k = chosen[a]
        repeated = False
        for e in range(a):
            if chosen[e] == k:
                repeated = True
        if repeated:
            continue
        if k < _VERTEX:
            d = dist[k]
            p = wp.vec3(pos[k, 0], pos[k, 1], pos[k, 2])
            n = wp.vec3(nor[k, 0], nor[k, 1], nor[k, 2])
        else:
            i = i0 + (k - _VERTEX) / 32
            j = j0 + (k - _VERTEX) % 32
            v = wp.vec3(x0 + float(i) * cell, y0 + float(j) * cell, h[i, j])
            d = bottom - (wp.transpose(rot) @ (v - origin))[2]
            p = v + 0.5 * d * up
            n = up
        count += write_contact(
            naconmax, count, d, p, make_frame(n),
            0.0, 0.0, condim, friction, solref, solreffriction, solimp,
            geoms, wp.vec2i(-1, -1), world,
            contact_dist, contact_pos, contact_frame, contact_includemargin,
            contact_friction, contact_solref, contact_solreffriction, contact_solimp,
            contact_dim, contact_geom, contact_efc_address, contact_worldid,
            contact_type, contact_geomcollisionid, nacon,
        )  # fmt: skip


@wp.kernel
def _body_contacts(
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_friction: wp.array2d[vec5],
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    naconmax: int,
    h: wp.array2d[float],
    hmax: wp.array2d[float],
    x0: float,
    y0: float,
    cell: float,
    terrain_geom: int,
    point_body: wp.array[int],
    point_geom: wp.array[int],
    points: wp.array[wp.vec3],
    radii: wp.array[float],
    contact_dist: wp.array[float],
    contact_pos: wp.array[wp.vec3],
    contact_frame: wp.array[wp.mat33],
    contact_includemargin: wp.array[float],
    contact_friction: wp.array[vec5],
    contact_solref: wp.array[wp.vec2],
    contact_solreffriction: wp.array[wp.vec2],
    contact_solimp: wp.array[vec5],
    contact_dim: wp.array[int],
    contact_geom: wp.array[wp.vec2i],
    contact_efc_address: wp.array2d[int],
    contact_worldid: wp.array[int],
    contact_type: wp.array[int],
    contact_geomcollisionid: wp.array[int],
    nacon: wp.array[int],
):
    world, k = wp.tid()
    body = point_body[k]
    c = xpos[world, body] + xmat[world, body] @ points[k]
    radius = radii[k]
    d, n, _p, _on_face = sphere_terrain(h, hmax, x0, y0, cell, c, radius)
    if d >= 0.0:
        return
    geoms = wp.vec2i(terrain_geom, point_geom[k])
    condim, friction, solref, solreffriction, solimp = contact_material_params(
        geom_condim, geom_priority, geom_solmix, geom_solref, geom_solimp, geom_friction,
        pair_dim, pair_solref, pair_solreffriction, pair_solimp, pair_friction,
        geoms, -1, world,
    )  # fmt: skip
    write_contact(
        naconmax, 0, d, c - n * (radius + 0.5 * d), make_frame(n),
        0.0, 0.0, condim, friction, solref, solreffriction, solimp,
        geoms, wp.vec2i(-1, -1), world,
        contact_dist, contact_pos, contact_frame, contact_includemargin,
        contact_friction, contact_solref, contact_solreffriction, contact_solimp,
        contact_dim, contact_geom, contact_efc_address, contact_worldid,
        contact_type, contact_geomcollisionid, nacon,
    )  # fmt: skip


@dataclass
class _Points:
    body: list[int]
    geom: list[int]
    local: list[np.ndarray]
    radius: list[float]


def _body_points(model: mujoco.MjModel, robot_geoms: list[int], spacing: float) -> _Points:
    """Spheres along the axis of every capsule and sphere geom in ``robot_geoms``."""
    out = _Points([], [], [], [])
    for g in robot_geoms:
        kind = model.geom_type[g]
        radius = float(model.geom_size[g, 0])
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            offsets = np.zeros(1)
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            half = float(model.geom_size[g, 1])
            offsets = np.linspace(-half, half, max(2, int(np.ceil(2 * half / spacing)) + 1))
        else:
            raise ValueError(f"no contact points for geom type {kind} of geom {g}")
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        for s in offsets:
            out.body.append(int(model.geom_bodyid[g]))
            out.geom.append(g)
            out.local.append(model.geom_pos[g] + rot.reshape(3, 3)[:, 2] * s)
            out.radius.append(radius)
    return out


class TerrainContacts:
    """Adds terrain contacts to a MuJoCo Warp model through its contact callback.

    ``feet`` maps an ankle-roll body to the geom that carries its friction. All
    other geoms in ``body_geoms`` touch the terrain through spheres on their axes.
    The terrain geom itself must not collide (contype = conaffinity = 0).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        grid: HeightGrid,
        terrain_geom: int,
        feet: dict[int, int],
        body_geoms: list[int] | None = None,
        spacing: float = 0.06,
    ):
        if model.geom_contype[terrain_geom] or model.geom_conaffinity[terrain_geom]:
            raise ValueError("the terrain geom must not collide on its own")
        device = str(grid.device)
        self.grid = grid
        self.terrain_geom = int(terrain_geom)
        self.foot_body = wp.array(list(feet.keys()), dtype=int, device=device)
        self.foot_geom = wp.array(list(feet.values()), dtype=int, device=device)
        self.rim = wp.array(RIM_POINTS, dtype=wp.vec3, device=device)
        points = _body_points(model, body_geoms or [], spacing)
        self.num_points = len(points.body)
        if self.num_points:
            self.point_body = wp.array(points.body, dtype=int, device=device)
            self.point_geom = wp.array(points.geom, dtype=int, device=device)
            self.point_local = wp.array(np.array(points.local), dtype=wp.vec3, device=device)
            self.point_radius = wp.array(points.radius, dtype=float, device=device)

    def attach(self, m) -> None:
        """Install on a Warp model. Capture graphs only after this call."""
        m.callback.contactfilter = self

    def __call__(self, m, d) -> None:
        g = self.grid
        shared = [
            m.geom_condim, m.geom_priority, m.geom_solmix, m.geom_solref, m.geom_solimp,
            m.geom_friction, m.pair_dim, m.pair_solref, m.pair_solreffriction, m.pair_solimp,
            m.pair_friction, d.xpos, d.xmat, d.naconmax,
            g.wp_heights, g.wp_block_max, g.x0, g.y0, g.cell, self.terrain_geom,
        ]  # fmt: skip
        c = d.contact
        outputs = [
            c.dist, c.pos, c.frame, c.includemargin, c.friction, c.solref, c.solreffriction,
            c.solimp, c.dim, c.geom, c.efc_address, c.worldid, c.type, c.geomcollisionid, d.nacon,
        ]  # fmt: skip
        wp.launch(
            _sole_contacts,
            dim=(d.nworld, self.foot_body.shape[0]),
            inputs=shared + [self.foot_body, self.foot_geom, self.rim],
            outputs=outputs,
            device=g.wp_heights.device,
        )
        if self.num_points:
            wp.launch(
                _body_contacts,
                dim=(d.nworld, self.num_points),
                inputs=shared
                + [self.point_body, self.point_geom, self.point_local, self.point_radius],
                outputs=outputs,
                device=g.wp_heights.device,
            )
