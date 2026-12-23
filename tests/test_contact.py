"""The terrain contacts against independent references."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import torch
import warp as wp

from sole2.contact import SOLE_POINTS, SOLE_RADIUS, TerrainContacts, sphere_terrain
from sole2.heightgrid import CELL, HeightGrid

DEVICE = "cuda:0"


@wp.kernel
def _probe(
    h: wp.array2d[float],
    hmax: wp.array2d[float],
    x0: float,
    y0: float,
    cell: float,
    c: wp.array[wp.vec3],
    r: wp.array[float],
    dist: wp.array[float],
    normal: wp.array[wp.vec3],
):
    i = wp.tid()
    d, n, _p, _on_face = sphere_terrain(h, hmax, x0, y0, cell, c[i], r[i])
    dist[i] = d
    normal[i] = n


def _rough(n=121, seed=0):
    """Steps, a pit and noise: vertical faces, edges and slopes."""
    rng = np.random.default_rng(seed)
    x = np.arange(n) * CELL
    h = 0.13 * np.floor(x / 0.3)[:, None] * np.ones((1, n))
    h[40:70, 30:60] -= 0.4
    h += rng.uniform(-0.01, 0.01, h.shape)
    return h.astype(np.float32)


@wp.kernel
def _nearest(mesh: wp.uint64, c: wp.array[wp.vec3], closest: wp.array[wp.vec3]):
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, c[i], 10.0)
    closest[i] = wp.mesh_eval_position(mesh, q.face, q.u, q.v)


def _closest_on_mesh(h, c):
    """Warp's own mesh query on the same triangles, as the reference."""
    n, m = h.shape
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    verts = np.stack([i * CELL, j * CELL, h], -1).reshape(-1, 3).astype(np.float32)
    a = (i[:-1, :-1] * m + j[:-1, :-1]).ravel()
    lower = np.stack([a, a + m, a + m + 1], -1)
    upper = np.stack([a, a + m + 1, a + 1], -1)
    faces = np.concatenate([lower, upper]).astype(np.int32).ravel()
    mesh = wp.Mesh(
        wp.array(verts, dtype=wp.vec3, device=DEVICE), wp.array(faces, dtype=int, device=DEVICE)
    )
    out = wp.zeros(len(c), dtype=wp.vec3, device=DEVICE)
    points = wp.array(c, dtype=wp.vec3, device=DEVICE)
    wp.launch(_nearest, len(c), [mesh.id, points], [out], device=DEVICE)
    return out.numpy()


@pytest.mark.parametrize("radius", [0.01, 0.045, 0.09])
def test_sphere_matches_exact_mesh_distance(radius):
    h = _rough()
    grid = HeightGrid(torch.from_numpy(h).to(DEVICE), 0.0, 0.0)
    rng = np.random.default_rng(1)
    count = 6000
    xy = rng.uniform(0.3, (h.shape[0] - 1) * CELL - 0.3, (count, 2)).astype(np.float32)
    ground = grid.sample(torch.from_numpy(xy).to(DEVICE)).cpu().numpy()
    z = ground + rng.uniform(-0.025, 1.5 * radius + 0.02, count)
    c = np.column_stack([xy, z]).astype(np.float32)

    dist = wp.zeros(count, dtype=float, device=DEVICE)
    normal = wp.zeros(count, dtype=wp.vec3, device=DEVICE)
    args = [grid.wp_heights, grid.wp_block_max, 0.0, 0.0, CELL]
    points = wp.array(c, dtype=wp.vec3, device=DEVICE)
    radii = wp.full(count, radius, dtype=float, device=DEVICE)
    wp.launch(_probe, count, args + [points, radii], [dist, normal], device=DEVICE)
    dist, normal = dist.numpy(), normal.numpy()

    closest = _closest_on_mesh(h, c)
    gap = np.linalg.norm(c - closest, axis=1)
    inside = z < ground
    exact = np.where(inside, -gap, gap) - radius
    touching = exact < -1e-5
    assert touching.sum() > 500 and (~touching).sum() > 500 and (inside & touching).sum() > 300
    assert (dist[~touching & (exact > 1e-5)] > 0).all()
    np.testing.assert_allclose(dist[touching], exact[touching], atol=2e-5)

    clear = touching & (gap > 1e-3)
    want = (c - closest) / np.maximum(gap, 1e-9)[:, None] * np.where(inside, -1, 1)[:, None]
    # On an edge two faces can be equally near; the distance above already agrees.
    agree = (normal[clear] * want[clear]).sum(1) > 0.999
    assert agree.mean() > 0.995


def _sole_model(friction=0.8):
    points = "".join(
        f'<geom type="sphere" size="{SOLE_RADIUS}" pos="{x} {y} {z}" contype="0" conaffinity="0"'
        f' mass="0" name="p{i}"/>'
        for i, (x, y, z) in enumerate(SOLE_POINTS)
    )
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><option timestep="0.005" iterations="20" ls_iterations="30"/>
      <worldbody>
        <geom name="terrain" type="plane" size="0 0 1" contype="0" conaffinity="0"/>
        <body name="foot" pos="1.5 1.5 0.2"><freejoint/>
          <inertial pos="0.039 0 0.0" mass="10" diaginertia="0.05 0.05 0.05"/>
          <geom name="foot" type="sphere" size="0.001" contype="0" conaffinity="0" priority="1"
                condim="3" friction="{friction}" mass="0"/>{points}
        </body>
      </worldbody></mujoco>""")


def _drop(h, friction=0.8, steps=400, quat=None, xy=(1.5, 1.5), z=0.1):
    model = _sole_model(friction)
    data = mujoco.MjData(model)
    grid = HeightGrid(torch.from_numpy(h.astype(np.float32)).to(DEVICE), 0.0, 0.0)
    contacts = TerrainContacts(
        model, grid, model.geom("terrain").id, {model.body("foot").id: model.geom("foot").id}
    )
    start = float(grid.sample(torch.tensor([xy], device=DEVICE))[0]) + z
    data.qpos[:3] = [*xy, start]
    if quat is not None:
        data.qpos[3:7] = quat
    mujoco.mj_forward(model, data)
    m = mjw.put_model(model)
    contacts.attach(m)
    d = mjw.put_data(model, data, nworld=2, nconmax=32, njmax=128)
    for _ in range(steps):
        mjw.step(m, d)
    return m, d


def test_flat_rest_carries_the_weight_on_the_patch_corners():
    m, d = _drop(np.zeros((121, 121)))
    assert not d.nacon.numpy()[0] > 2 * 9
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    np.testing.assert_allclose(qvel, 0, atol=2e-3)
    np.testing.assert_allclose(qpos[0, 2], 0.035, atol=2e-3)
    force = wp.zeros(d.naconmax, dtype=wp.spatial_vector, device=DEVICE)
    ids = wp.array(np.arange(d.naconmax), dtype=int, device=DEVICE)
    mjw.contact_force(m, d, ids, False, force)
    n = d.nacon.numpy()[0]
    np.testing.assert_allclose(force.numpy()[:n, 0].sum(), 2 * 10 * 9.81, rtol=2e-3)
    # The contact geoms are the terrain and the foot, so mjlab's sensors can match them.
    geoms = d.contact.geom.numpy()[:n]
    assert (geoms == [m_id for m_id in (0, 1)]).all()


@pytest.mark.parametrize("degrees, slides", [(20, False), (45, True)])
def test_friction_cone_on_a_slope(degrees, slides):
    x = np.arange(121) * CELL
    h = np.tan(np.radians(degrees)) * (3.0 - x)[:, None] * np.ones((1, 121))
    half = np.radians(degrees) / 2
    _, d = _drop(h, 0.8, steps=120, quat=[np.cos(half), 0, np.sin(half), 0], z=0.05)
    speed = np.linalg.norm(d.qvel.numpy()[0, :3])
    assert (speed > 0.5) == slides


@pytest.mark.parametrize("overhang, holds", [(0.02, True), (0.075, True), (0.14, False)])
def test_edge_support_ends_where_the_ground_ends(overhang, holds):
    """The mass sits 3.9 cm ahead of the ankle and the toe is 14.1 cm ahead of it."""
    h = np.zeros((121, 121))
    h[61:] = -0.6  # The top ends at x = 1.5 m.
    _, d = _drop(h, steps=300, xy=(1.5 - 0.141 + overhang, 1.5), z=0.05)
    fell = d.qpos.numpy()[0, 2] < -0.05 or abs(d.qpos.numpy()[0, 5]) > 0.2
    assert fell != holds


def test_a_tilted_sole_on_an_edge_is_pushed_along_its_own_normal():
    """A 0.2 m step under the middle of a sole pitched 15 degrees toe down."""
    import mujoco_warp as mjw

    h = np.zeros((41, 41), np.float32)
    h[20:] = -0.2
    grid = HeightGrid(torch.from_numpy(h).cuda(), -0.5, -0.5)
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="terrain" type="plane" size="0 0 1" contype="0" conaffinity="0"/>
      <body name="foot"><freejoint/>
        <geom name="foot" type="sphere" size="0.001" mass="1" contype="0" conaffinity="0"/>
      </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    pitch = np.radians(15)
    up = np.array([np.sin(pitch), 0.0, np.cos(pitch)])
    edge = np.array([19 * grid.cell - 0.5, 0.0, 0.0])  # last vertex of the upper ground
    # The edge lies 1 mm inside the sole, 5 cm ahead of the ankle.
    along = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    data.qpos[:3] = edge - 0.05 * along + (0.035 - 0.001) * up
    data.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
    mujoco.mj_forward(model, data)
    with wp.ScopedDevice("cuda:0"):
        m, d = mjw.put_model(model), mjw.put_data(model, data, nworld=1, nconmax=20, njmax=80)
        foot = model.body("foot").id
        TerrainContacts(model, grid, 0, {foot: model.geom("foot").id}).attach(m)
        mjw.kinematics(m, d)
        mjw.collision(m, d)
    n = int(d.nacon.numpy()[0])
    dist, frame = d.contact.dist.numpy()[:n], d.contact.frame.numpy()[:n]
    normal, pos = frame.reshape(n, 3, 3)[:, 0], d.contact.pos.numpy()[:n]
    ahead = pos[:, 0] > edge[0] - 0.004
    assert ahead.any() and np.allclose(dist[ahead], -0.001, atol=2e-4)
    assert np.allclose(normal[ahead], up, atol=1e-4)
