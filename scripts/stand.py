"""Do robots that are told to stand stay where they are?

Usage: python scripts/stand.py CHECKPOINT... [--encoder ENCODER.pt] [--errors 1] [--walk 0]
       [--seconds 12] [--bare]
1024 robots on six kinds of ground at level 3 (stairs of 10 cm, slopes of 9 degrees) stand from
the first moment, as when the policy takes over on the robot, or walk for ``--walk`` seconds and
then have one second to stop. Their attitude sensor, gyroscope, joint zeros and load are as wrong
as in training, times ``--errors``. Every checkpoint gets the same robots. The robot's controller
helps the policy to stay in its place (sole2.deploy.Anchor); ``--bare`` leaves that out.

The benchmark cannot tell: it has no robot that stands. A policy that has become better on it
may still creep away at a few cm/s when the attitude sensor is a degree wrong.
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper

from sole2.deploy import ANCHOR
from sole2.load import load_policy, reads_freely
from sole2.maps import to_frame
from sole2.task import WalkEnv, make_env_cfg
from sole2.walk import WalkCfg

ROBOTS = 1024
KINDS = ("flat", "rough", "ridges", "stairs_up", "stairs_down", "slopes")
SEEDS = (1000, 1004)
"""At level 3 the first slope leads up from the start and the second one down."""
GROUNDS = (*KINDS[:-1], "slope up", "slope down")


def standing_cfg(errors: float, encoder: str | None):
    walk = WalkCfg(
        names=KINDS, levels=(3,), seeds=SEEDS, encoder=encoder,
        stand_share=1.0, roam_share=0.0, hump_share=0.0, imu_error=errors * WalkCfg().imu_error,
    )  # fmt: skip
    cfg = make_env_cfg(ROBOTS, walk)
    del cfg.events["push"], cfg.events["schedule"], cfg.terminations["bad_step"]
    for event, name in (("torso_mass", "ranges"), ("encoder_bias", "bias_range")):
        given = cfg.events[event].params
        given[name] = tuple(errors * v for v in given[name])
    return cfg


def hold(walk, place: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
    """What sole2.deploy.Anchor does, for all robots at once; returns their places."""
    pose = walk._pose()
    way = pose[:, :2] - place
    way = way * (ANCHOR["leash"] / way.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)
    place = pose[:, :2] - way
    walk.imu_error[:, 3:5] = error - ANCHOR["gain"] * to_frame(place[:, None], pose)[:, 0]
    return place


def moved(env: RslRlVecEnvWrapper, policy, walks: float, seconds: float, bare: bool):
    """How far (m) each robot gets from where it should stand, its ground, and who fell."""
    walk = env.unwrapped.walk
    where = lambda: walk.robot.data.root_link_pos_w[:, :2].clone()  # noqa: E731
    with torch.inference_mode():
        torch.manual_seed(7)
        obs, _ = env.reset()
        walk.pause[:, 0], walk.pause[:, 1] = walks, 1e6
        seed, kind = walk.tile // len(KINDS), walk.tile % len(KINDS)
        start, ground = where(), torch.where(kind == len(KINDS) - 1, kind + seed, kind)
        far, over = torch.zeros(ROBOTS, device="cuda"), torch.zeros(ROBOTS, device="cuda").bool()
        dt = env.unwrapped.step_dt
        halt = round((walks + 1.0) / dt) if walks else 0
        error, place = walk.imu_error[:, 3:].clone(), where()
        holds = round((walks + ANCHOR["halt"]) / dt)
        for step in range(halt + round(seconds / dt)):
            obs, _, done, _ = env.step(policy(obs))
            over |= done.bool()
            start = where() if step < halt else start
            if step < holds:
                place = where()
            elif not bare:
                place = hold(walk, place, error)
            far = torch.where(over, far, (where() - start).norm(dim=-1))
    return far.cpu().numpy(), ground.cpu().numpy(), over.cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--encoder")
    p.add_argument("--errors", type=float, default=1.0)
    p.add_argument("--walk", type=float, default=0.0)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--bare", action="store_true")
    a = p.parse_args()
    cfg, freely = standing_cfg(a.errors, a.encoder), {reads_freely(c) for c in a.checkpoints}
    if len(freely) > 1:
        raise SystemExit("policies of the two trainers read maps differently: one kind at a time")
    cfg.walk.free_lookups = freely.pop()
    env = RslRlVecEnvWrapper(WalkEnv(cfg, "cuda:0"))
    lines = []
    for checkpoint in a.checkpoints:
        policy = load_policy(checkpoint, env)
        far, ground, fell = moved(env, policy, a.walk, a.seconds, a.bare)
        shares = ", ".join(f"over {d} m {100 * (far > d).mean():.1f}%" for d in (0.3, 0.5, 1.0))
        by = (f"{k} {100 * (far[ground == i] > 0.5).mean():.0f}%" for i, k in enumerate(GROUNDS))
        lines.append(
            f"{checkpoint}: moved {100 * np.median(far):.0f} cm (median), {shares}; "
            f"fell {100 * fell.mean():.1f}%\n    over 0.5 m on {', '.join(by)}"
        )
    env.close()
    first = f"after {a.walk:.0f} s of walking" if a.walk else "from the first moment"
    alone = ", without the controller's help" if a.bare else ""
    print(
        f"{ROBOTS} robots told to stand for {a.seconds:.0f} s {first}, errors x {a.errors}{alone}"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
