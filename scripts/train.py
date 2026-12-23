"""Train the walking policy.

Usage: python scripts/train.py NAME [--iterations N] [--envs N] [--resume CHECKPOINT]
       [--encoder ENCODER.pt] [--hold CHECKPOINT]
Logs and checkpoints go to outputs/runs/NAME. Without an encoder, maps are drawn from the
true terrain with imitated errors; with one, simulated sensors feed it on every robot. With
``--hold`` the policy stays close to that of the checkpoint wherever the robot walks ahead.
"""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from sole2.task import WalkEnv, make_env_cfg, make_runner_cfg
from sole2.walk import WalkCfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--iterations", type=int, default=12000)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--resume")
    p.add_argument("--encoder")
    p.add_argument("--hold")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path("outputs/runs") / a.name
    if out.exists() and not a.resume:
        raise SystemExit(f"{out} exists; choose another name or pass --resume")
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_env_cfg(a.envs, WalkCfg(encoder=a.encoder))
    cfg.seed = a.seed
    env = RslRlVecEnvWrapper(WalkEnv(cfg, "cuda:0"))
    runner_cfg = make_runner_cfg(a.iterations, a.name)
    runner_cfg.seed = a.seed
    runner = MjlabOnPolicyRunner(env, asdict(runner_cfg), str(out), "cuda:0")
    if a.hold:
        runner.load(a.hold)
        runner.alg.hold()
    if a.resume:
        runner.load(a.resume)
    runner.learn(a.iterations - runner.current_learning_iteration, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    main()
