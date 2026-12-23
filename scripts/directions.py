"""Evaluate a checkpoint in all directions and at all speeds that the sticks can ask for.

Usage: python scripts/directions.py CHECKPOINT [--encoder ENCODER.pt] [--only follow|cross|drive]
       [--out FOLDER] [--bare]

follow  How well are commands followed? A flat floor and every mixture of ahead, sideways and
        turning: 95 commands, 24 robots each, mean velocities from the second to the tenth second.
cross   The benchmark (scripts/benchmark.py) in eight directions: 3.5 m within 20 s without a
        fall, while the robot faces where it did at the start. Robots with different commands
        cross the same ground along the same lines.
drive   An operator moves the sticks every 2 to 5 s for half a minute (sole2.sticks) and stays on
        the tile. Success is not to fall. What the robot was doing half a second before a fall
        tells which moves are dangerous. Half of the operators only steer: they never push the
        stick sideways or back.

Robots differ in gains, torso mass and delay, as in ``benchmark.py --matched``. The robot's
controller keeps them on their course when they walk sideways or back and in their place when they
stand (sole2.deploy.Course and Anchor); ``--bare`` leaves that out.
"""

import argparse
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from benchmark import LEVELS, bench_cfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_from_euler_xyz, wrap_to_pi
from stand import hold

from sole2 import terrain
from sole2.deploy import COURSE
from sole2.sticks import AHEAD, BACK, MOVES, SIDE, STEERING, TURN, Operator
from sole2.task import WalkEnv, make_runner_cfg
from sole2.walk import GOAL, STANDING

CROSSINGS = (
    *((0, v) for v in (0.3, 0.5, 0.7, 1.0)),
    *((way, v) for way in (45, -45, 135, -135, 180) for v in (0.3, 0.5)),
    *((way, v) for way in (90, -90) for v in (0.3, 0.4)),
)
"""Direction of travel, in degrees to the left of where the robot faces, and speed (m/s)."""
NAMES = {0: "ahead", 45: "ahead left", 90: "left", 135: "back left", 180: "back",
         -135: "back right", -90: "right", -45: "ahead right"}  # fmt: skip
BATCH, REPEATS = 12, 2
SLIPS = 0.02
"""Typical error (m/s) of the way that the robot's controller measures with the legs."""


class Trial:
    """An environment whose robots do what a script tells them, and what became of them."""

    def __init__(self, checkpoint: str, cfg, seconds: float, bare: bool = False):
        cfg.episode_length_s = seconds + 1.0
        self.env = RslRlVecEnvWrapper(WalkEnv(cfg, "cuda:0"))
        runner = MjlabOnPolicyRunner(self.env, asdict(make_runner_cfg(1, "ways")), None, "cuda:0")
        runner.load(checkpoint)
        self.policy = runner.get_inference_policy("cuda:0")
        self.walk, self.n = self.env.unwrapped.walk, self.env.num_envs
        self.steps, self.bare = round(seconds / self.env.unwrapped.step_dt), bare
        self._reset, self._judge = self.walk.reset, self.walk._judge_walk
        self.walk.reset, self.walk._judge_walk = self._place, self._watch
        self.walk.roam[:] = True  # robots that follow sticks
        self.command = torch.zeros(self.n, 3, device="cuda")
        self.yaw: torch.Tensor | None = None
        self.start = self.walk.tile_centre[self.walk.tile].clone()

    def pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.walk.robot.data
        return data.root_link_pos_w[:, :2], data.heading_w

    def _place(self, ids: torch.Tensor) -> None:
        """Start robots where the script wants them."""
        w = self.walk
        self._reset(ids)
        if self.yaw is not None:
            xy, yaw = self.start[ids], self.yaw[ids]
            around = 0.15 * xy.new_tensor([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]])
            ground = w.grid.sample(xy[:, None] + around).amax(1)
            zero = torch.zeros_like(yaw)
            z = (ground + STANDING + 0.01)[:, None]
            pose = torch.cat([xy, z, quat_from_euler_xyz(zero, zero, yaw)], -1)
            w.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
            w.start[ids], w.heading[ids] = xy, yaw
            w.stance_z[ids] = w.ref[ids] = ground[:, None]
        w.next_drift[ids] = 1e9  # no sticks but the script's
        w.drift[ids] = self.command[ids]

    def _watch(self) -> None:
        """After every step, before any robot starts over."""
        self._judge()
        if not self.over.all():
            self.see()
            ends = self.walk.fell | self.walk.left_tile
            self.fell |= self.walk.fell & ~self.over
            self.over |= ends

    def _on_course(self) -> torch.Tensor:
        """The command as sole2.deploy.Course corrects it, for all robots at once."""
        ask, (at, yaw) = self.command.clone(), self.pose()
        c, s = torch.cos(yaw), torch.sin(yaw)
        turn = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
        way = (turn @ ask[:, :2, None])[..., 0]
        way = way / way.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        off = self.off - (at - self.last) - self.slip
        off = off - (off * way).sum(-1, keepdim=True) * way
        off = off * (COURSE["leash"] / off.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)
        straight = (ask[:, 1] == 0) & (ask[:, 0] >= 0)
        self.off, self.last = torch.where(straight[:, None], 0.0, off), at.clone()
        ask[:, :2] += COURSE["gain"] * (off[:, None] @ turn)[:, 0] * ~straight[:, None]
        return ask

    def run(self, before=lambda k: None, see=lambda: None) -> None:
        """One walk of every robot: ``before(k)`` step k and ``see()`` after it."""
        self.see = see
        self.over = torch.ones(self.n, dtype=torch.bool, device="cuda")
        with torch.inference_mode():
            obs, _ = self.env.reset()
            self.over, self.fell = torch.zeros_like(self.over), torch.zeros_like(self.over)
            self.off, self.last = torch.zeros(self.n, 2, device="cuda"), self.pose()[0].clone()
            rng = torch.Generator("cuda").manual_seed(2)
            self.slip = 0.02 * SLIPS * torch.randn(self.n, 2, generator=rng, device="cuda")
            for k in range(self.steps):
                before(k)
                self.walk.drift = self.command.clone() if self.bare else self._on_course()
                obs, _, _, _ = self.env.step(self.policy(obs))
                if self.over.all():
                    break


def follow(checkpoint: str, encoder: str | None, bare: bool) -> dict[str, np.ndarray]:
    grid = [(x, y, r) for x in (-BACK, -0.25, 0.0, 0.3, 0.5, 0.7, AHEAD)
            for y in (-SIDE, -0.2, 0.0, 0.2, SIDE) for r in (-TURN, -0.5, 0.0, 0.5, TURN)
            if math.hypot(x / (AHEAD if x > 0 else BACK), y / SIDE) < 1.001
            and abs(y) / SIDE + abs(r) / TURN < 1.001]  # fmt: skip
    cfg = bench_cfg(0.7, ("flat",) * 14, (1,), tuple(range(14)), 1, encoder, matched=True)
    cfg.scene.num_envs = 24 * len(grid)
    cfg.walk.imu_error = 0.015
    del cfg.terminations["left_tile"]
    trial = Trial(checkpoint, cfg, 10.0, bare)
    inner = (trial.walk.tile_centre.abs().amax(-1) < 40).nonzero()[:, 0]  # far from the edge
    trial.walk.tile[:] = inner[torch.randint(len(inner), (trial.n,), device="cuda")]
    trial.walk.left_tile = torch.zeros_like(trial.walk.fell)
    asked = torch.tensor(grid, device="cuda").repeat(24, 1)
    trial.command = asked.clone()
    total, count = torch.zeros_like(asked), torch.zeros(trial.n, device="cuda")
    lead = torch.zeros(trial.n, device="cuda")
    last = trial.pose()

    def see() -> None:
        nonlocal last
        now = trial.pose()
        now = now[0].clone(), now[1].clone()
        trial.walk.left_tile[:] = False
        if trial.env.unwrapped.episode_length_buf[0] > 100:
            way, yaw = now[0] - last[0], last[1]
            c, s = torch.cos(yaw), torch.sin(yaw)
            moved = [c * way[:, 0] + s * way[:, 1], c * way[:, 1] - s * way[:, 0]]
            step = torch.stack([*moved, wrap_to_pi(now[1] - yaw)], -1)
            on = ~(trial.over | trial.walk.fell)
            total[on] += step[on]
            lead[on] += wrap_to_pi(trial.walk.heading - now[1])[on]
            count[on] += 1
        last = now

    trial.run(see=see)
    done, lead = total / (0.02 * count.clamp(min=1))[:, None], lead / count.clamp(min=1)
    trial.env.close()
    out = {"asked": asked, "done": done, "lead": lead, "fell": trial.fell}
    return {k: v.cpu().numpy() for k, v in out.items()}


def cross(checkpoint: str, encoder: str | None, bare: bool) -> dict[str, np.ndarray]:
    cfg = bench_cfg(0.7, robots=BATCH, encoder=encoder, matched=True)
    trial = Trial(checkpoint, cfg, 20.0, bare)
    walk, tiles = trial.walk, len(trial.walk.tile_centre)
    rng = torch.Generator("cuda").manual_seed(0)
    line = 2 * math.pi * torch.rand(REPEATS, tiles, generator=rng, device="cuda")
    shift = 0.3 * torch.rand(REPEATS, tiles, 2, generator=rng, device="cuda") - 0.15
    way, speed = torch.tensor(CROSSINGS, device="cuda").T
    way = torch.deg2rad(way)
    tile = walk.tile
    copy = torch.arange(trial.n, device="cuda") // tiles
    parts = []
    for batch in range(len(CROSSINGS) * REPEATS // BATCH):
        slot = batch * BATCH + copy
        which, repeat = slot % len(CROSSINGS), slot // len(CROSSINGS)
        toward = line[repeat, tile]
        trial.start = walk.tile_centre[tile] + shift[repeat, tile]
        trial.yaw = wrap_to_pi(toward - way[which])
        v = speed[which]
        trial.command = torch.stack(
            [v * torch.cos(way[which]), v * torch.sin(way[which]), 0 * v], -1
        )
        ahead = torch.stack([torch.cos(toward), torch.sin(toward)], -1)
        side = torch.stack([-ahead[:, 1], ahead[:, 0]], -1)
        ok = torch.zeros(trial.n, dtype=torch.bool, device="cuda")
        far, aside, seconds = (torch.zeros(trial.n, device="cuda") for _ in range(3))

        def see(ahead=ahead, side=side, ok=ok, far=far, aside=aside, seconds=seconds) -> None:
            gone = trial.pose()[0] - trial.start
            on = ~trial.over
            far[on], aside[on] = (gone * ahead).sum(-1)[on], (gone * side).sum(-1)[on]
            seconds[on] += 0.02
            arrived = on & (far > GOAL) & ~walk.fell
            ok[arrived] = True
            trial.over |= arrived

        begin = time.time()
        trial.run(see=see)
        print(f"  batch {batch + 1}: {trial.n} walks in {time.time() - begin:.0f} s, "
              f"{100 * ok.float().mean():.1f}% arrived", flush=True)  # fmt: skip
        parts.append({"which": which, "repeat": repeat, "tile": tile, "line": toward, "ok": ok,
                      "fell": trial.fell, "far": far, "aside": aside, "seconds": seconds,
                      "kind": walk.tile_column[tile], "level": walk.tile_row[tile]})  # fmt: skip
    out = {k: torch.cat([p[k] for p in parts]).cpu().numpy() for k in parts[0]}
    trial.env.close()
    return out


def drive(checkpoint: str, encoder: str | None, bare: bool) -> dict[str, np.ndarray]:
    cfg = bench_cfg(0.7, robots=6, encoder=encoder, matched=True)
    trial = Trial(checkpoint, cfg, 30.0, bare)
    walk, half = trial.walk, trial.n // 2
    centre = walk.tile_centre[walk.tile]
    rng = torch.Generator("cuda").manual_seed(1)
    operators = [Operator(half, rng, moves=moves) for moves in (MOVES, STEERING)]
    move = torch.zeros(trial.n, dtype=torch.long, device="cuda")
    recent = move.repeat(25, 1)
    spent = torch.zeros(trial.n, len(MOVES), device="cuda")
    blame, seconds, stood = move - 1, spent[:, 0].clone(), spent[:, 0].clone()
    place, error = trial.pose()[0].clone(), torch.zeros(trial.n, 2, device="cuda")

    def before(k: int) -> None:
        nonlocal place, stood
        at, yaw = trial.pose()
        for i, operator in enumerate(operators):
            part = slice(i * half, (i + 1) * half)
            operator.update(0.02 * k, (at - centre)[part], yaw[part])
            trial.command[part], move[part] = operator.command, operator.move
        recent[k % 25] = move
        # What the robot's controller adds while it stands.
        stood = torch.where(move == 0, stood + 0.02, 0.0)
        place = torch.where((stood > 1.0)[:, None], place, at)
        if not bare:
            place = hold(walk, place, error)
        trial.step = k

    def see() -> None:
        on = ~trial.over
        spent[on, move[on]] += 0.02
        seconds[on] += 0.02
        falls = on & walk.fell
        blame[falls] = recent[(trial.step + 1) % 25 if trial.step >= 25 else 0][falls]

    begin = time.time()
    trial.run(before, see)
    print(f"  {trial.n} drives in {time.time() - begin:.0f} s", flush=True)
    steers = torch.arange(trial.n, device="cuda") >= half
    out = {"steers": steers, "fell": trial.fell, "seconds": seconds, "blame": blame, "spent": spent,
           "kind": walk.tile_column[walk.tile], "level": walk.tile_row[walk.tile]}  # fmt: skip
    trial.env.close()
    return {k: v.cpu().numpy() for k, v in out.items()}


# --- Tables ---------------------------------------------------------------------------------


def tell_follow(r: dict[str, np.ndarray]) -> None:
    asked, done, fell = r["asked"], r["done"], r["fell"]
    error = done - asked
    print(f"follow: {len(asked)} robots, {fell.sum()} fell")
    print("  typical error (root mean square): ahead {:.2f}, sideways {:.2f} m/s, turning {:.2f} "
          "rad/s".format(*np.sqrt((error[~fell] ** 2).mean(0))))  # fmt: skip
    for turn in (0.5, 1.0):
        on = np.isclose(np.abs(asked[:, 2]), turn) & ~fell
        lead = np.degrees(r["lead"][on] * np.sign(asked[on, 2]))
        print(f"  turning at {turn} rad/s the robot is {np.median(lead):.0f} degrees behind (median; "
              f"nine in ten {np.percentile(lead, 5):.0f} to {np.percentile(lead, 95):.0f})")  # fmt: skip
    rows = [(x, 0, 0) for x in (-0.5, -0.25, 0.3, 0.5, 0.7, 1.0)]
    rows += [(0, y, 0) for y in (0.4, 0.2, -0.2, -0.4)] + [(0, 0, t) for t in (1, 0.5, -0.5, -1)]
    rows += [(0.5, 0.2, 0), (0.5, -0.2, 0), (-0.25, 0.2, 0), (-0.25, -0.2, 0),
             (0.7, 0, 1), (0.7, 0, -1), (1.0, 0, 1), (-0.5, 0, 1), (0, 0.4, 1), (0, 0.4, -1)]  # fmt: skip
    print(f"  {'asked: ahead, left, turning':32s}{'done (mean)':>22s}   spread between robots")
    for row in rows:
        on = np.isclose(asked, row).all(1) & ~fell
        mean, spread = done[on].mean(0), done[on].std(0)
        print("  {:+6.2f} {:+6.2f} {:+6.2f}          ".format(*row)
              + "  {:+6.2f} {:+6.2f} {:+6.2f}".format(*mean)
              + "     {:.2f} {:.2f} {:.2f}".format(*spread))  # fmt: skip


def tell_cross(r: dict[str, np.ndarray]) -> None:
    family = np.array([terrain.BY_NAME[k].family for k in terrain.ALL])[r["kind"]]
    level = np.array(LEVELS)[r["level"]]
    families = list(dict.fromkeys(k.family for k in terrain.KINDS))
    print(f"cross: {len(level)} walks; success in %")
    print(f"  {'':18s}{'all':>6s}{'L1-5':>6s}{'L7-10':>7s}" + "".join(f"{f:>11s}" for f in families)
          + "   fell  aside(cm)  m/s")  # fmt: skip
    for i, (way, speed) in enumerate(CROSSINGS):
        on = r["which"] == i
        ok = r["ok"]
        cells = [on, on & (level <= 5), on & (level > 5)]
        line = f"  {NAMES[way]:12s}{speed:4.1f}  " + "{:6.1f}{:6.1f}{:7.1f}".format(
            *(100 * ok[c].mean() for c in cells)
        )
        line += "".join(f"{100 * ok[on & (family == f)].mean():11.1f}" for f in families)
        there = on & ok
        pace = np.median(GOAL / r["seconds"][there])
        print(f"{line}{100 * r['fell'][on].mean():7.1f}{100 * np.abs(r['aside'][there]).mean():8.0f}"
              f"{pace:9.2f}")  # fmt: skip


def tell_drive(r: dict[str, np.ndarray]) -> None:
    family = np.array([terrain.BY_NAME[k].family for k in terrain.ALL])[r["kind"]]
    level = np.array(LEVELS)[r["level"]]
    families = list(dict.fromkeys(k.family for k in terrain.KINDS))
    stood, pits = ~r["fell"], ~np.isin(family, ("rough", "stairs"))
    for steers, name in ((False, "all sticks"), (True, "only ahead and turning")):
        on = r["steers"] == steers
        print(f"drive, {name}: {on.sum()} robots for half a minute; not fallen in %")
        print(f"  {'level':8s}" + "".join(f"{f:>11s}" for f in families) + f"{'all':>8s}")
        for v in LEVELS:
            row = "".join(
                f"{100 * stood[on & (level == v) & (family == f)].mean():11.0f}" for f in families
            )
            print(f"  {v:<8d}{row}{100 * stood[on & (level == v)].mean():8.1f}")
        print(f"  {'falls per minute of':22s}{'L1-5 without pits':>20s}{'L1-5 with pits':>17s}"
              f"{'L7-10':>9s}")  # fmt: skip
        for i, move in enumerate(STEERING if steers else MOVES):
            cells = [on & (level <= 5) & ~pits, on & (level <= 5) & pits, on & (level > 5)]
            rate = [60 * (r["blame"][c] == i).sum() / r["spent"][c, i].sum() for c in cells]
            print(f"  {move:22s}{rate[0]:20.2f}{rate[1]:17.2f}{rate[2]:9.2f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--encoder")
    p.add_argument("--only", choices=("follow", "cross", "drive"))
    p.add_argument("--bare", action="store_true")
    p.add_argument("--out", default="outputs/directions")
    a = p.parse_args()
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    parts = {"follow": (follow, tell_follow), "cross": (cross, tell_cross),
             "drive": (drive, tell_drive)}  # fmt: skip
    for name in [a.only] if a.only else parts:
        torch.manual_seed(0)
        measure, tell = parts[name]
        result = measure(a.checkpoint, a.encoder, a.bare)
        np.savez_compressed(folder / f"{name}.npz", **result)
        tell(result)


if __name__ == "__main__":
    main()
