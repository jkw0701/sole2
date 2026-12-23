"""Walk in MuJoCo's own simulator with the exported networks and the robot's control loop.

Usage: python scripts/sim2sim.py EXPORT_DIR [--kinds flat,stairs_up] [--levels 3] [--speed 0.7]
       [--truth] [--friction 1.0] [--seeds 1] [--workers 8] [--out NAME]
       [--flaws 1.0 [--only mounts]] [--circle SECONDS] [--wait SECONDS] [--push NEWTONS]
       [--stop SECONDS] [--ways 0,90,180] [--drive SECONDS [--steer]] [--physics isaac]
       [--film OUT.mp4 [--sensors]]
``--kinds all --levels 1,3,5,7,9,10 --seeds 2`` walks the paper's whole benchmark once.

An independent check before the robot: MuJoCo (not MuJoCo Warp) simulates the robot on its
own heightfield contacts at 500 Hz and casts the sensors' rays while the robot moves. The
robot's own code (deploy/mapper.py and sole2.deploy.Controller) turns the raw points, the
IMU and the joints into maps and joint targets. ``--truth`` replaces the maps by the true
terrain. Everything runs on the CPU, one walk per process.

``--flaws`` makes every robot differ from its drawing, as real ones do: see ``Flaws``. At 1.0
the errors are what a careful assembly leaves, at 2.0 twice as large. ``--circle`` tests
endurance: the robot is steered around a circle 2 m wide and succeeds if it does not fall in
that time. With ``--wait`` it first stands for a while, which an encoder must be trained for.
With ``--push`` something shoves the torso sideways for 0.15 s every 3 s, standing or walking.
With ``--stop`` it walks for that long and is then told to stand: it succeeds if it comes to a
halt within a second and is less than 50 cm from there 12 s later (the metres printed).

``--ways`` walks in other directions than ahead: degrees to the left of where the robot faces,
which it keeps doing. With ``--drive`` an operator moves the sticks every 2 to 5 s for that long
(sole2.sticks), with ``--steer`` never sideways or back; success is not to fall, and what the
robot was doing half a second before a fall is printed.

``--physics isaac`` lets the engine of Isaac Sim (PhysX) move the robot instead of MuJoCo; the
rest stays the same (sole2.isaac). Isaac Sim 4.5 is expected in ~/isaacsim or in $ISAACSIM.
``--film`` makes a video of all walks of the run side by side, so there should be few; with
``--sensors`` they come one after the other, each beside the encoder's map, the depth picture and
the LiDAR's points.
"""

import argparse
import json
import math
import multiprocessing
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from film import Notes, film

from sole2 import terrain
from sole2.deploy import Controller
from sole2.heightgrid import HeightGrid
from sole2.isaac import Body, Server
from sole2.labels import LabelModel, TerrainLabel
from sole2.maps import NX, NY, cell_centres, smooth, to_world
from sole2.mjrobot import DT, SWEEP_EVERY, Eyes, Footing, build, tile_heights
from sole2.sticks import MOVES, STEERING, Operator
from sole2.walk import HIGH_STEPS, STANDING

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy"))
from mapper import Mapper, State  # noqa: E402

KINDS_OF_FLAWS = ("friction", "motors", "load", "delay", "mounts", "zeros", "imu", "beams")


class Flaws:
    """What a robot differs in from its model; drawn for each walk, in units of ``size``."""

    def __init__(self, size: float, only: str | None, rng: np.random.Generator):
        def on(name: str) -> float:
            return size if only in (None, name) else 0.0

        self.slippery = 0.4 * on("friction") * rng.uniform()  # taken off the floor's friction
        self.gains = 1 + 0.1 * on("motors") * rng.uniform(-1, 1, (2, 29))
        self.stiction = 0.02 * on("motors") * rng.uniform(0, 1, 29)  # of the torque limit
        self.load = on("load") * rng.uniform(-1, 3)  # kg on the torso
        self.lag = int(round(on("delay") * rng.uniform(0, 0.012) / DT))  # targets, in steps
        self.map_lag = int(round(on("delay") * rng.uniform(0, 0.04) / DT))
        self.shift = 0.01 * on("mounts") * rng.normal(size=(2, 3))  # of LiDAR and camera (m)
        self.twist = math.radians(1.0) * on("mounts") * rng.normal(size=(2, 3))
        self.zeros = 0.01 * on("zeros") * rng.normal(size=29)  # of the joint encoders (rad)
        self.tilt = 0.01 * on("imu") * rng.normal(size=2)  # rad
        self.drift = 0.01 * on("imu") * rng.normal(size=3)  # of the gyroscope (rad/s)
        self.pull = 0.05 * max(on("imu"), 1.0) * rng.normal(size=3)  # of the accelerometer
        self.mixing = min(0.5 * on("beams"), 1.0)  # of LiDAR beams that light two surfaces

    def build(self, model: mujoco.MjModel) -> None:
        for k in range(model.nu):
            joint = model.actuator_trnid[k, 0]
            dof = model.jnt_dofadr[joint]
            stiff, damp = self.gains[:, dof - 6]
            model.actuator_gainprm[k, 0] *= stiff
            model.actuator_biasprm[k, 1] *= stiff
            model.actuator_biasprm[k, 2] *= damp
            limit = model.actuator_forcerange[k, 1]
            model.dof_frictionloss[dof] += self.stiction[dof - 6] * limit
        model.body_mass[model.body("torso_link").id] += self.load

    def mounts(self, robot: dict) -> dict:
        """The robot's constants with the sensors where they really are."""
        out = dict(robot)
        for i, k in enumerate(("lidar_mount", "camera_mount")):
            pos, turn = robot[k]
            out[k] = (np.array(pos) + self.shift[i], np.array(turn) + self.twist[i])
        return out

    def attitude(self, quat: np.ndarray) -> np.ndarray:
        out = np.zeros(4)
        wrong = np.array([1.0, *(0.5 * self.tilt), 0.0])
        mujoco.mju_mulQuat(out, wrong / np.linalg.norm(wrong), quat)
        return out


TOWARD = {0: "ahead", 45: "ahead left", 90: "left", 135: "back left", 180: "back",
          -45: "ahead right", -90: "right", -135: "back right"}  # fmt: skip
POLICY_EVERY = 10
MAP_DELAY = 25
"""Simulation steps until a sweep's map is ready (50 ms)."""


class TrueMap:
    """The map without errors, for telling mistakes of walking from those of seeing."""

    def __init__(self, grid: HeightGrid, model: LabelModel):
        self.grid, self.label = grid, TerrainLabel(model, grid)

    def __call__(self, pelvis, yaw: float) -> np.ndarray:
        pose = torch.tensor([[pelvis[0], pelvis[1], yaw]], dtype=torch.float32)
        points = to_world(cell_centres("cpu").view(1, -1, 2), pose)
        zero = torch.tensor([pelvis[2] - STANDING], dtype=torch.float32)
        height = (self.grid.sample(points, self.label.blurred) - zero).view(1, NX, NY)
        where = torch.cat([points, pose[:, None, 2:].expand(-1, points.shape[1], -1)], -1)
        hold = torch.sigmoid(self.label(where, zero[:, None].expand(-1, points.shape[1])))
        sigma = torch.full_like(height, 0.01)
        return torch.stack([height, sigma, smooth(height), hold.view(1, NX, NY)], 1).numpy()


def walk(
    robot, see, model, eyes, flaws, start, yaw, speed, circle=0.0, wait=0.0, push=0.0, stop=0.0,
    way=0.0, operator=None, drive=0.0, step=mujoco.mj_step, notes=None, footing=None,
) -> dict:  # fmt: skip
    """One walk facing ``yaw``, in the direction ``way`` from there; success is 3.5 m without a
    fall, and with ``footing`` a step into a pit is one. An ``operator`` drives the robot around
    its start instead."""
    data = mujoco.MjData(model)
    data.qpos[:3] = start
    data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    data.qpos[7:] = robot.q0
    # The model lists its motors in another order than its joints.
    joints = [model.joint(model.actuator_trnid[k, 0]).name for k in range(model.nu)]
    motor = [robot.robot["joints"].index(j) for j in joints]
    data.ctrl[:] = robot.q0[motor]
    robot.reset()
    mujoco.mj_forward(model, data)
    mapper = see if isinstance(see, Mapper) else None
    if mapper:
        mapper.reset()
        image, shot = eyes.depth(data), 0.0
    ready: list[tuple[int, int, np.ndarray]] = []
    sent: list[tuple[int, np.ndarray]] = []
    taken, reached, torque = 0, 0.0, 0.0
    low = float(data.qpos[2]) - STANDING
    ankles = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    seconds = wait + (circle or drive or (stop + 13.0 if stop else 20.0))
    halted, recent = data.qpos[:2].copy(), []
    hub, aim = np.array(start[:2]) + [-math.sin(yaw), math.cos(yaw)], yaw
    torso, shove = model.body("torso_link").id, 0.0
    for k in range(int(seconds / DT)):
        now = k * DT
        if circle and now >= wait:
            out = data.qpos[:2] - hub
            back = min(max(math.hypot(*out) - 1.0, -0.8), 0.8)
            aim = math.atan2(out[1], out[0]) + math.pi / 2 + back
        if push and k % round(3.0 / DT) == round(1.0 / DT):
            shove = eyes.rng.uniform(-math.pi, math.pi)
        pushed = push if 1.0 <= now % 3.0 < 1.15 else 0.0
        data.xfrc_applied[torso, :2] = pushed * math.cos(shove), pushed * math.sin(shove)
        if mapper:
            eyes.step(data, k)
        if notes:
            notes.add(k, data, eyes, robot, taken, image if mapper else None)
        if k % POLICY_EVERY == 0:
            quat, q = flaws.attitude(data.qpos[3:7]), data.qpos[7:] + flaws.zeros
            gyro = data.qvel[3:6] + flaws.drift  # MuJoCo gives it in the pelvis' frame
            robot.feel(gyro, quat, q, data.qfrc_actuator[6:])
            if mapper:
                mapper.feel(State(now, quat, q, robot.odometry.moved.copy()))
        if k % SWEEP_EVERY == 0:
            view = mapper.map(now, *eyes.sweep(), image, shot) if mapper else see(*eyes.pose(data))
            ready.append((k + MAP_DELAY + flaws.map_lag, k, view))
            if k == 0:  # the robot stands until it has seen something
                robot.map, taken = ready.pop()[2], 0
        if ready and k >= ready[0][0]:
            _, taken, robot.map = ready.pop(0)
        if k % POLICY_EVERY == 0:
            _, heading = eyes.pose(data)
            walks = now >= wait and not (stop and now >= wait + stop)
            if now < wait + stop + 1.0:
                halted = data.qpos[:2].copy()
            sticks = [speed * math.cos(way), speed * math.sin(way), 0.0] if walks else [0.0] * 3
            if operator and walks:
                offset = torch.tensor(data.qpos[None, :2] - np.array(start[:2]))
                operator.update(now, offset, torch.tensor([heading]))
                sticks = operator.command[0].tolist()
                recent = [*recent[-24:], int(operator.move[0])]
                # Turning moves the heading that is to be kept, as in the robot's controller.
                aim = aim + sticks[2] * DT * POLICY_EVERY if any(sticks) else heading
            if any(sticks):
                sticks[2] = max(-1.0, min(1.0, math.remainder(aim - heading, 2 * math.pi)))
            target = robot.act(
                gyro, quat, q.astype(np.float32), data.qvel[6:].astype(np.float32),
                sticks, (k - taken) * DT,
            )  # fmt: skip
        if mapper and k % SWEEP_EVERY == SWEEP_EVERY - 2 * POLICY_EVERY:
            image, shot = eyes.depth(data), now  # the newest picture is a little old
        step(model, data)
        accel = data.sensor("imu_lin_acc").data + flaws.pull + eyes.rng.normal(0, 0.3, 3)
        robot.push(accel, flaws.attitude(data.qpos[3:7]), DT)
        if k % POLICY_EVERY == 0:
            sent.append((k + 1 + flaws.lag, target - flaws.zeros))
        if sent and k >= sent[0][0]:  # targets reach the motors 4 ms after the state was read
            data.ctrl[:] = sent.pop(0)[1][motor]
        torque = max(torque, float(np.abs(data.actuator_force).max()))
        toward = yaw + way
        gone = (data.qpos[0] - start[0]) * math.cos(toward)
        gone += (data.qpos[1] - start[1]) * math.sin(toward)
        reached = max(reached, gone)
        up = data.xmat[eyes.pelvis].reshape(3, 3)[2, 2]
        under = float(data.xpos[ankles, 2].min())
        sunk = footing is not None and k % POLICY_EVERY == 0 and footing.sunk(data)
        if up < 0.342 or data.qpos[2] - under < 0.3 or data.qpos[2] < low - 1.0 or sunk:
            out = {"ok": False, "metres": gone, "seconds": now, "torque": torque, "fell": True}
            return {**out, "doing": MOVES[recent[0]]} if recent else out
        if drive and np.abs(data.qpos[:2] - start[:2]).max() > 3.75:  # the tile ends
            break
        if gone > 3.5 and not circle and not stop and not drive:
            return {"ok": True, "metres": gone, "seconds": now, "torque": torque, "fell": False}
    crept = math.dist(data.qpos[:2], halted)
    done = circle > 0 or drive > 0 or (stop > 0 and crept < 0.5)
    gone = crept if stop else gone
    return {"ok": done, "metres": gone, "seconds": now, "torque": torque, "fell": False}


tools: dict = {}


def prepare(folder: str, truth: bool, isaac: bool, film: bool) -> None:
    torch.set_num_threads(1)
    tools["isaac"], tools["film"] = isaac, film
    tools["robot"] = Controller(folder)
    if truth:
        tools["label"] = LabelModel.load("outputs/labels/label_model.pt", "cpu").eval()
    else:
        tools["mapper"] = Mapper(folder, threads=1)


@torch.no_grad()
def job(task) -> dict:
    (kind, level, seed, speed, friction, size, only, circle, wait, push, stop, way, drive,
     moves) = task  # fmt: skip
    draw = [seed, level, [k.name for k in terrain.KINDS].index(kind)]
    rng, flaws = np.random.default_rng(draw), Flaws(size, only, np.random.default_rng([*draw, 1]))
    tiles = terrain.load([kind], [level], (seed,))
    grid, centre = HeightGrid.from_tiles(tiles, "cpu"), tiles.centres[0, 0]
    heights = tile_heights(tiles, 0, 0)
    model = build(heights, centre, friction - flaws.slippery)
    flaws.build(model)
    robot = tools["robot"]
    see = tools["mapper"] if "mapper" in tools else TrueMap(grid, tools["label"])
    # As in training: above the highest ground near the feet.
    around = 0.15 * np.array([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]])
    ground = float(grid.sample(torch.tensor(centre[:2] + around, dtype=torch.float32)).amax())
    start = [float(centre[0]), float(centre[1]), ground + 0.78]
    yaw = rng.uniform(-math.pi, math.pi)
    # The same line over the terrain whichever way the robot faces.
    way = math.radians(way)
    eyes = Eyes(model, grid, flaws.mounts(robot.robot), rng, flaws.mixing)
    hand = torch.Generator().manual_seed(int(np.random.default_rng([*draw, 2]).integers(2**31)))
    operator = Operator(1, hand, moves=moves) if drive else None
    if tools["isaac"] and "server" not in tools:
        tools["server"] = Server()  # not in prepare: a pool restarts a worker that fails there
    body = Body(tools["server"], model, heights, centre) if tools["isaac"] else None
    step, notes = body.step if body else mujoco.mj_step, Notes() if tools["film"] else None
    footing = None if kind in HIGH_STEPS else Footing(model, grid)
    out = walk(robot, see, model, eyes, flaws, start, yaw - way, speed, circle, wait, push, stop,
               way, operator, drive, step, notes, footing)  # fmt: skip
    if body:
        body.close()
    if notes:
        out["clip"] = {
            "frames": notes.frames, "points": notes.points, "heights": heights, "centre": centre,
            "facing": math.degrees(yaw - way), "end": "done" if out["ok"] else "fell",
            "asked": (speed * math.cos(way), speed * math.sin(way), 0.0),
        }  # fmt: skip
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--kinds", default="flat,stairs_up,stairs_down,stones")
    p.add_argument("--levels", default="3")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--speed", type=float, default=0.7)
    p.add_argument("--friction", type=float, default=1.0)
    p.add_argument("--truth", action="store_true")
    p.add_argument("--flaws", type=float, default=0.0)
    p.add_argument("--only", choices=KINDS_OF_FLAWS)
    p.add_argument("--circle", type=float, default=0.0)
    p.add_argument("--wait", type=float, default=0.0)
    p.add_argument("--push", type=float, default=0.0)
    p.add_argument("--stop", type=float, default=0.0)
    p.add_argument("--ways", default="0")
    p.add_argument("--drive", type=float, default=0.0)
    p.add_argument("--steer", action="store_true")
    p.add_argument("--physics", choices=("mujoco", "isaac"), default="mujoco")
    p.add_argument("--film")
    p.add_argument("--sensors", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", help="write the table to outputs/bench/NAME.json")
    a = p.parse_args()
    kinds = terrain.ALL if a.kinds == "all" else tuple(a.kinds.split(","))
    levels, ways = (tuple(int(v) for v in x.split(",")) for x in (a.levels, a.ways))
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    moves = STEERING if a.steer else MOVES
    jobs = [
        (kind, level, seed, a.speed, a.friction, a.flaws, a.only, a.circle, a.wait, a.push, a.stop,
         way, a.drive, moves)
        for way in ways
        for level in levels
        for kind in kinds
        for seed in range(1000, 1000 + a.seeds)
    ]  # fmt: skip
    ok, clips, isaac = [], [], a.physics == "isaac"
    with multiprocessing.get_context("spawn").Pool(
        min(a.workers, len(jobs)), prepare, (a.folder, a.truth, isaac, bool(a.film))
    ) as pool:
        for (kind, level, seed, *rest), out in zip(jobs, pool.imap(job, jobs), strict=True):
            ok.append(out["ok"])
            if a.film:
                engine = "Isaac Sim (PhysX)" if isaac else "MuJoCo"
                toward = TOWARD.get(rest[-3], f"{rest[-3]} degrees")
                title = f"{engine}: {kind} {level}, {toward}"
                clips.append({**out["clip"], "title": title, "ground": (kind, level, seed)})
            end = "ok  " if out["ok"] else "fell" if out["fell"] else "slow"
            way = f"{rest[-3]:+5d} deg  " if len(ways) > 1 else ""
            print(f"{way}{kind:18s} level {level:2d} seed {seed}  {end}  {out['metres']:5.2f} m in {out['seconds']:5.2f} s"
                  f"  largest torque {out['torque']:4.0f} Nm  {out.get('doing', '')}", flush=True)  # fmt: skip
    if clips:
        # Every ground in a row of its own, walked in all directions.
        order = list(dict.fromkeys(c["ground"] for c in clips))
        film(a.film, sorted(clips, key=lambda c: order.index(c["ground"])), a.sensors)
    share = len(jobs) // len(ways)
    for i, way in enumerate(ways if len(ways) > 1 else ()):
        print(f"{way:+5d} deg: success {sum(ok[i * share : (i + 1) * share])}/{share}")
    print(f"success {sum(ok)}/{len(jobs)}")
    if len(jobs) < 2 or not (a.kinds == "all" or a.out):
        return
    from benchmark import report

    result = {
        "ok": np.array(ok, dtype=float),
        "kind": np.array([kinds.index(j[0]) for j in jobs]),
        "level": np.array([levels.index(j[1]) for j in jobs]),
    }
    table = report(result, kinds, levels)
    if a.out:
        path = Path("outputs/bench") / f"{a.out}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        names = ("folder", "speed", "friction", "truth", "flaws", "only", "circle", "wait", "push",
                 "stop", "ways", "drive", "steer", "physics")  # fmt: skip
        about = {k: getattr(a, k) for k in names}
        path.write_text(json.dumps({**table, **about}, indent=1))
        print("written", path)


if __name__ == "__main__":
    main()
