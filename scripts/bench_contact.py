"""Physics throughput of the G1 on one rough 2.5 cm terrain, by contact method.

Usage: python scripts/bench_contact.py {points,hfield,plane} NUM_ENVS [SECONDS] [CONE]

``points`` is sole2.contact, ``hfield`` is MuJoCo Warp's own heightfield
collision, ``plane`` is flat ground. Only physics is timed (4 steps of 5 ms).
"""

import sys
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mjlab.entity import Entity

from sole2.contact import TerrainContacts
from sole2.heightgrid import CELL, HeightGrid
from sole2.robot import robot_cfg

mode, nworld = sys.argv[1], int(sys.argv[2])
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
cone = sys.argv[4] if len(sys.argv) > 4 else "pyramidal"
rng = np.random.default_rng(0)
n = int(32.0 / CELL)
half = (n - 1) * CELL / 2
x = np.arange(n) * CELL
height = (0.12 * np.floor(x / 0.32)[:, None] % 1.2 + rng.uniform(0, 0.02, (n, n))).astype("f")
if mode == "plane":
    height[:] = 0

spec = Entity(robot_cfg()).spec
kind = mujoco.mjtGeom
if mode == "hfield":
    top = float(height.max())
    hf = spec.add_hfield(name="terrain", size=[half, half, top, 0.5], nrow=n, ncol=n)
    hf.userdata = (height / top).T.flatten().tolist()
    spec.worldbody.add_geom(name="terrain", type=kind.mjGEOM_HFIELD, hfieldname="terrain")
else:
    on = int(mode == "plane")
    spec.worldbody.add_geom(
        name="terrain", type=kind.mjGEOM_PLANE, size=[0, 0, 1], contype=on, conaffinity=on
    )
model = spec.compile()
model.opt.timestep, model.opt.iterations, model.opt.ls_iterations = 0.005, 10, 20
if cone == "elliptic":
    model.opt.cone, model.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
data.qpos[2] = 10.0
mujoco.mj_forward(model, data)

m = mjw.put_model(model)
d = mjw.put_data(model, data, nworld=nworld, nconmax=60, njmax=300)
if mode == "points":
    names = [model.geom(g).name for g in range(model.ngeom)]
    foot = {
        model.body(f"{s}_ankle_roll_link").id: names.index(f"{s}_foot4_collision")
        for s in ("left", "right")
    }
    body = [g for g, k in enumerate(names) if k.endswith("_collision") and "_foot" not in k]
    grid = HeightGrid(torch.from_numpy(height).cuda(), -half, -half)
    TerrainContacts(model, grid, names.index("terrain"), foot, body).attach(m)

qpos = d.qpos.numpy()
qpos[:, 0:2] = rng.uniform(-half + 1, half - 1, (nworld, 2))
ix = np.clip(((qpos[:, :2] + half) / CELL).astype(int), 0, n - 1)
qpos[:, 2] = height[ix[:, 0], ix[:, 1]] + 0.84
d.qpos = wp.array(qpos, dtype=float)
start = wp.clone(d.qpos)
with wp.ScopedCapture() as capture:
    for _ in range(4):
        mjw.step(m, d)
for _ in range(20):
    wp.capture_launch(capture.graph)
wp.synchronize()
t0, steps, ncon, nefc = time.perf_counter(), 0, [], []
while time.perf_counter() - t0 < budget:
    for _ in range(5):
        wp.capture_launch(capture.graph)
    steps += 5
    wp.synchronize()
    ncon.append(int(d.nacon.numpy()[0]) / nworld)
    nefc.append(d.nefc.numpy())
    if steps % 50 == 0:  # Stand the robots up again.
        wp.copy(d.qpos, start)
        d.qvel.zero_()
dt = time.perf_counter() - t0
dev = wp.get_device("cuda:0")
nefc = np.concatenate(nefc)
print(
    f"RESULT {mode:7s} envs={nworld} control-steps/s={steps * nworld / dt:,.0f} "
    f"contacts/env={np.mean(ncon):.1f} nefc mean={nefc.mean():.0f} p99.9={np.percentile(nefc, 99.9):.0f} "
    f"max={nefc.max()} finite={bool(np.isfinite(d.qpos.numpy()).all())} "
    f"gpu={(dev.total_memory - dev.free_memory) / 2**20:,.0f}MiB",
    flush=True,
)
