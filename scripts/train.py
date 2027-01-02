"""Train the walking policy.

Usage: python scripts/train.py NAME [--iterations N] [--envs N] [--resume CHECKPOINT]
       [--encoder ENCODER.pt] [--hold CHECKPOINT]
       [--only-ledges | --only-stones | --ledges SPECIALIST]
Logs and checkpoints go to outputs/runs/NAME. Without an encoder, maps are drawn from the
true terrain with imitated errors; with one, simulated sensors feed it on every robot. With
``--hold`` the policy stays close to that of the checkpoint wherever the robot walks ahead.
``--only-ledges`` turns a finished policy into a specialist for
single steps of up to 0.7 m, ``--ledges`` goes on with it on all kinds and teaches it to climb
as that specialist does, while ``--hold`` then counts for all directions.
"""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from sole2 import terrain
from sole2.task import WalkEnv, make_env_cfg, make_runner_cfg
from sole2.walk import WalkCfg

LEDGES = dict(
    names=(*terrain.TRAIN, "ledges"),
    focus=(("ledges", 10.0),),
    threshold_climb=((0, 0.5), (1, 0.5)),
    step_size=((22000, 0.01), (26000, 0.01), (27000, 0.002)),
)
"""Settings for iterations 22,000 to 27,000, in which the policy takes over what the specialist can."""
ONLY_LEDGES = dict(
    names=("flat", "ledges"),
    aside=((0, 0.0), (1, 0.0)),
    threshold_climb=((22000, 0.2), (23000, 0.2), (24000, 0.5)),
    entropy=((22000, 0.0005), (24000, 0.0005), (24500, 0.0)),
    step_size=((22000, 0.01), (24500, 0.01), (25000, 0.002)),
)
"""Settings for iterations 22,000 to 25,000. Within 400 iterations the specialist climbs steps of
0.5 m that the training on all kinds does not learn in 1000."""

ONLY_STONES = dict(
    names=("flat", "stones", "random_stones", "rocks", "beams", "slats"),
    aside=((0, 0.0), (1, 0.0)),
    precise=0.5,
    entropy=((27000, 0.0005), (29000, 0.0005), (29500, 0.0)),
    step_size=((27000, 0.01), (31500, 0.01), (32000, 0.002)),
)
"""Settings for iterations 27,000 to 32,000: nothing but sparse footholds. Even with a map without
errors the policy fails there, mostly with feet that land a few centimetres beside a good spot."""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--iterations", type=int, default=12000)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--resume")
    p.add_argument("--encoder")
    p.add_argument("--hold")
    kinds = p.add_mutually_exclusive_group()
    kinds.add_argument("--only-ledges", action="store_true")
    kinds.add_argument("--only-stones", action="store_true")
    kinds.add_argument("--ledges", metavar="SPECIALIST")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.ledges and not a.hold:
        p.error("--ledges needs --hold: the first policy leads wherever the specialist does not")
    stage = LEDGES | {"expert": a.ledges} if a.ledges else {}
    stage = ONLY_LEDGES if a.only_ledges else ONLY_STONES if a.only_stones else stage
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path("outputs/runs") / a.name
    if out.exists() and not a.resume:
        raise SystemExit(f"{out} exists; choose another name or pass --resume")
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_env_cfg(a.envs, WalkCfg(encoder=a.encoder, **stage))
    cfg.seed = a.seed
    env = RslRlVecEnvWrapper(WalkEnv(cfg, "cuda:0"))
    runner_cfg = make_runner_cfg(a.iterations, a.name)
    runner_cfg.seed = a.seed
    runner = MjlabOnPolicyRunner(env, asdict(runner_cfg), str(out), "cuda:0")
    if a.ledges:
        runner.load(a.ledges)
        runner.alg.follow()
    if a.hold:
        runner.load(a.hold)
        runner.alg.hold()
    if a.resume:
        runner.load(a.resume)
    runner.learn(a.iterations - runner.current_learning_iteration, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    main()
