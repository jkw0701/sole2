"""Let the programs that run on the robot walk a simulated robot, in real time.

Usage: python scripts/live_test.py EXPORT_DIR [--kind stairs_up] [--level 3] [--seed 1000]
       [--speed 0.7] [--way 0] [--flat] [--tour] [--log FOLDER]
       [--fault maps|data|fall|numbers|type|other]

The last check before the robot. sole_ctrl and the map maker run in processes of their own and
exchange the same messages as on the robot (DDS for motors and joints, UDP for maps); MuJoCo
takes the place of the robot, its LiDAR and its camera. The robot hangs on a crane, stands up,
is lowered, walks 3.5 m and stops, all by the buttons of the remote control. Everything runs
in a network of its own that reaches nothing outside this process, least of all a real robot.
``--way 180`` walks back, 90 to the left, in degrees as in scripts/sim2sim.py.

With ``--tour`` the sticks are pushed one after the other instead, 2.5 s each, and the robot has
to go where a hand on them wants it: forward, back, left, right, turning, mixtures.

``--fault`` breaks something and checks what sole_ctrl does: the maps stop, the robot's data
stop, the robot is pushed over, a knee reports a torque that is not a number, it is another
machine type, or another program commands it.

Build first: cmake --build outputs/controller_build --target sole_ctrl dds_bridge
"""

import argparse
import math
import multiprocessing
import os
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from sole2 import terrain
from sole2.deploy import robot_constants
from sole2.heightgrid import HeightGrid
from sole2.mjrobot import DT, SWEEP_EVERY, Eyes, Footing, build, tile_heights
from sole2.robot import MACHINE_TYPE
from sole2.sticks import LEG, TOUR
from sole2.walk import HIGH_STEPS

ROOT = Path(__file__).parents[1]
BUILD = ROOT / "outputs" / "controller_build"
SENSED = struct.Struct("<97f40sI")
ORDERED = struct.Struct("<4B145f")
KEYS = {"R1": 0, "L1": 1, "L2": 5, "A": 8, "B": 9, "X": 10, "up": 12}
LATE = 0.05
"""A simulator that fell this far (s) behind the clock was starved by other programs. The robot's
programs then got their data late, and a failure says nothing about them (exit code 3)."""
STAND, LOWER, FREE, WALK, GO, BREAK = 1.0, 4.8, 5.8, 6.5, 7.0, 9.0
"""Seconds: stand up, lower the crane, let go, walk, push the stick, break something."""


def make_maps(folder: str, inbox) -> None:
    """The map maker as on the robot, but the sensors' messages come from the simulator."""
    sys.path.insert(0, str(ROOT / "deploy"))
    from map_node import MapServer

    server, last = MapServer(folder), time.time()
    while (item := inbox.get()) is not None:
        kind, *data = item
        server.on_cloud(*data) if kind == "cloud" else server.on_depth(*data)
        if time.time() - last > 2:
            last = time.time()
            print("   ", server.report(), flush=True)


def remote(*keys: str, sticks=(0.0, 0.0, 0.0)) -> bytes:
    """The remote control's message; ``sticks`` as in ``TOUR``."""
    pressed = sum(1 << KEYS[k] for k in keys)
    lx, ly, rx = sticks
    return struct.pack("<2sH5f16x", b"\x00\x00", pressed, lx, rx, 0, 0, ly)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--kind", default="flat")
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--speed", type=float, default=0.7)
    p.add_argument("--way", type=float, default=0.0)
    p.add_argument("--flat", action="store_true", help="walk without maps, on flat ground")
    p.add_argument("--tour", action="store_true", help="push the sticks one after the other")
    p.add_argument("--fault", choices=("maps", "data", "fall", "numbers", "type", "other"))
    p.add_argument("--log", default="outputs/live")
    a = p.parse_args()
    if "SOLE_ALONE" not in os.environ:
        alone = 'ip link set lo up && SOLE_ALONE=1 exec "$@"'
        os.execvp("unshare", ["unshare", "-rn", "sh", "-c", alone, "sh", sys.executable, *sys.argv])
    a.type, a.late = 11 if a.fault == "type" else MACHINE_TYPE, 0.0
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    robot = robot_constants()
    rng = np.random.default_rng(a.seed)
    tiles = terrain.load([a.kind], [a.level], (a.seed,))
    grid, centre = HeightGrid.from_tiles(tiles, "cpu"), tiles.centres[0, 0]
    model = build(tile_heights(tiles, 0, 0), centre)
    data, eyes = mujoco.MjData(model), Eyes(model, grid, robot, rng)
    joints = [model.joint(model.actuator_trnid[k, 0]).name for k in range(model.nu)]
    motor = [robot["joints"].index(j) for j in joints]
    ground = float(grid.sample(torch.tensor(np.array([centre[:2]]), dtype=torch.float32))[0])
    yaw = rng.uniform(-math.pi, math.pi)
    data.qpos[7:] = np.array(robot["default_pos"]) * 0.3
    limits = model.actuator_forcerange.copy()

    port = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    port.bind(("127.0.0.1", 5202))
    port.setblocking(False)
    context = multiprocessing.get_context("spawn")
    inbox = context.Queue()
    maps = context.Process(target=make_maps, args=(a.folder, inbox), daemon=True)
    if not a.flat:
        maps.start()
    bridge = subprocess.Popen([BUILD / "dds_bridge"])
    command = [BUILD / "sole_ctrl", a.folder, "--network", "lo", "--speed", str(a.speed),
               "--log", a.log, *(["--flat"] if a.flat else [])]  # fmt: skip
    others = []
    if a.fault == "other":
        others.append(subprocess.Popen([BUILD / "dds_bridge", "rival"]))
    control = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    try:
        if a.fault in ("type", "other"):
            walk = _refuses(control, port, data, motor, a.type)
        else:
            walk = _walk(
                a, model, data, eyes, inbox, port, motor, limits, ground, centre, yaw, maps
            )
    finally:
        control.terminate()
        end = time.monotonic() + 3  # the robot goes limp before the program ends
        while control.poll() is None and time.monotonic() < end:
            _send(port, data, motor, remote(), a.type)
            time.sleep(0.01)
        for program in (control, bridge, *others):
            program.kill()
        inbox.put(None)
        inbox.cancel_join_thread()  # the map maker may be gone already
    print(f"    the simulator was at most {1e3 * a.late:.0f} ms late")
    print(walk)
    if re.match("walked|as it should", walk):
        raise SystemExit(0)
    if a.late > LATE:
        print("DOES NOT COUNT: this computer was too busy to simulate in real time")
        raise SystemExit(3)
    raise SystemExit(1)


def _send(port, data, motor, buttons: bytes, kind: int, garbled: bool = False) -> None:
    tau = np.zeros(29)
    tau[motor] = data.actuator_force
    tau[3] = math.nan if garbled else tau[3]
    accel = data.sensor("imu_lin_acc").data
    if not data.qvel[:6].any():  # held by the crane, which the simulator's sensor does not know
        accel = data.xmat[1].reshape(3, 3).T @ [0, 0, 9.81]
    values = np.concatenate(
        [data.qpos[3:7], data.qvel[3:6], accel, data.qpos[7:], data.qvel[6:], tau]
    )
    port.sendto(SENSED.pack(*values, buttons, kind), ("127.0.0.1", 5201))


def _refuses(control, port, data, motor, kind: int) -> str:
    """Whether the controller ends by itself, without a single motor command."""
    for _ in range(1000):
        _send(port, data, motor, remote(), kind)
        time.sleep(0.01)
        if control.poll() is not None:
            return f"as it should, sole_ctrl refused to start (code {control.returncode})"
    return "sole_ctrl STARTED although it should not"


def _walk(a, model, data, eyes, inbox, port, motor, limits, ground, centre, yaw, maps) -> str:
    pose = np.array([centre[0], centre[1], 0.0, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    order, stopped, latest = None, None, 0.0
    pictures: list = []
    footing = None if a.kind in HIGH_STEPS else Footing(model, eyes.grid)
    data.qpos[:7] = [*pose[:2], ground + 0.86, *pose[3:]]
    mujoco.mj_forward(model, data)
    for _ in range(1500):  # the controller first makes sure that it is alone
        _send(port, data, motor, remote(), a.type)
        time.sleep(0.01)
        try:
            order = ORDERED.unpack(port.recv(1024))
            break
        except BlockingIOError:
            pass
    else:
        return "NO MOTOR COMMANDS for 15 s"
    begin = time.time()
    truth = open(Path(a.log) / "truth", "wb", buffering=0)  # noqa: SIM115
    moved, end = np.zeros((len(TOUR), 4)), GO + LEG * len(TOUR)
    for k in range(int(40 / DT)):
        t = k * DT
        if t < FREE:  # on the crane
            down = min(max((t - LOWER) / (FREE - LOWER), 0), 1)
            pose[2] = ground + 0.86 - 0.10 * down
            data.qpos[:7], data.qvel[:6] = pose, 0
        way = math.radians(a.way)
        gone = float((data.qpos[:2] - centre[:2]) @ [math.cos(yaw + way), math.sin(yaw + way)])
        if stopped is None and (t > end if a.tour else gone > 3.5):
            stopped = t
        leg = min(max(int((t - GO) / LEG), 0), len(TOUR) - 1)
        buttons = remote()
        if STAND < t < STAND + 0.1:
            buttons = remote("L2", "up")
        elif WALK < t < WALK + 0.1:
            buttons = remote("R1", "X")
        elif t > GO and stopped is None:
            there = (-round(math.sin(way), 3), round(math.cos(way), 3), 0)
            buttons = remote(sticks=TOUR[leg][1] if a.tour else there)
        if not a.flat:
            if k and k % 5 == 0:
                eyes.lidar(data, begin + t, 2000)
            if k and k % SWEEP_EVERY == 0:
                inbox.put(("cloud", *eyes.sweep()))
            if k % SWEEP_EVERY == SWEEP_EVERY - 30:
                pictures.append((t + 0.04, eyes.depth(data), begin + t))
            if pictures and t >= pictures[0][0]:  # a picture arrives 40 ms after it was taken
                inbox.put(("depth", *pictures.pop(0)[1:]))
        if not (a.fault == "data" and t > BREAK):
            _send(port, data, motor, buttons, a.type, a.fault == "numbers" and t > BREAK)
        try:
            while True:
                order = ORDERED.unpack(port.recv(1024))
                latest = t
        except BlockingIOError:
            pass
        if order:
            valid, mode_pr, kind, enabled, *rest = order
            q, dq, tau, kp, kd = (np.array(v)[motor] for v in np.reshape(rest, (5, 29)))
            assert valid and mode_pr == 0 and enabled == 29 and kind == a.type
            assert not dq.any() and not tau.any() and np.isfinite(rest).all()
            model.actuator_gainprm[:, 0] = kp
            model.actuator_biasprm[:, 1], model.actuator_biasprm[:, 2] = -kp, -kd
            data.ctrl[:] = q
        else:
            model.actuator_gainprm[:, 0] = model.actuator_biasprm[:, 1] = 0
        model.actuator_forcerange[:] = limits
        truth.write(np.r_[begin + t, data.qpos[:7]].tobytes())  # time and pose of the pelvis
        mujoco.mj_step(model, data)
        facing = data.xmat[eyes.pelvis].reshape(3, 3)[:2, 0]
        up = data.xmat[eyes.pelvis].reshape(3, 3)[2, 2]
        if stopped is None and GO + LEG * leg + 1.0 < t:  # one second to follow the sticks
            x, y = data.qvel[:2]
            c, s = facing / np.linalg.norm(facing)
            moved[leg] += [c * x + s * y, c * y - s * x, data.qvel[5], 1]
        broken = a.fault is not None and t > BREAK
        if broken and a.fault == "maps":
            maps.kill()
            speed = float(np.linalg.norm(data.qvel[:2]))
            if t > BREAK + 1.5 and speed > 0.4:
                return f"STILL WALKS at {speed:.2f} m/s, 1.5 s after the last map"
            if t > BREAK + 5:
                return "as it should, the robot stood for 3.5 s after the maps had stopped"
        elif broken:
            data.xfrc_applied[eyes.torso, 1] = 250 if a.fault == "fall" else 0
            if not np.any(kp):
                if a.fault in ("data", "numbers"):
                    return f"as it should, the robot went limp {1e3 * (t - BREAK):.0f} ms later"
                if up < math.cos(0.9):
                    return f"as it should, the robot went limp at {math.acos(up):.2f} rad of tilt"
                return f"WENT LIMP at {math.acos(up):.2f} rad of tilt already"
            if t > BREAK + (5 if a.fault == "fall" else 0.2):
                return "DID NOT go limp"
        if (
            t > FREE
            and not (broken and a.fault == "fall")
            and (
                up < 0.5
                or data.qpos[2] < ground - 3
                or (footing and k % 10 == 0 and footing.sunk(data))
            )
        ):
            return f"FELL after {gone:.2f} m, {t - GO:.1f} s after the stick was pushed"
        if t > STAND and t - latest > 0.1:
            return f"NO MOTOR COMMANDS for 0.1 s at {t:.1f} s"
        if stopped is not None and t > stopped + 2:
            still = float(np.linalg.norm(data.qvel[:2]))
            if a.tour:
                return _followed(moved, a.log, begin)
            return (
                f"walked 3.5 m in {stopped - GO:.1f} s and stood for 2 s, still moving at"
                f" {still:.2f} m/s"
            )
        ahead = begin + (k + 1) * DT - time.time()
        a.late = max(a.late, -ahead)
        if ahead > 0:
            time.sleep(ahead)
    return f"TOO SLOW: {gone:.2f} m in {40 - GO:.0f} s"


def _followed(moved: np.ndarray, log: str, begin: float) -> str:
    """Whether every stick gave the policy the command, and moved the robot the way, it stands for."""
    sys.path.insert(0, str(ROOT / "deploy"))
    from read_log import read

    steps, _ = read(sorted(Path(log).glob("*.steps"))[-1])
    leg = (steps["time"] - begin - GO) / LEG
    for i, (name, _, wanted) in enumerate(TOUR):
        got = np.median(steps["command"][(leg > i + 0.2) & (leg < i + 0.9), :2], axis=0)
        if np.abs(got - wanted[:2]).max() > 0.02:
            return f"WRONG COMMAND at the sticks for {name}: {got.round(2)} instead of {wanted[:2]}"
    done, wanted = moved[:, :3] / moved[:, 3:], np.array([w for _, _, w in TOUR])
    for (name, _, w), d in zip(TOUR, done, strict=True):
        print("    {:18s} asked {:+.2f} {:+.2f} {:+.2f}, went {:+.2f} {:+.2f} {:+.2f}"
              " (ahead, left in m/s, turning left in rad/s)".format(name, *w, *d))  # fmt: skip
    # Turning the other way round takes a second or two, and a slope speeds the robot up.
    share = done / np.where(wanted == 0, 1, wanted)
    right = np.where(wanted == 0, np.abs(done) < 0.25, (share > 0.25) & (share < 2.0))
    if right.all():
        return "walked wherever the sticks asked and stopped"
    return "DID NOT FOLLOW the sticks"


if __name__ == "__main__":
    main()
