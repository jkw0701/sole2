"""Train a walking policy through a learned model of the robot, as the paper does.

Usage: python scripts/train_model.py NAME [--iterations N] [--robots N] [--resume CHECKPOINT]
Logs and checkpoints go to outputs/model_runs/NAME, with the commit that made them. So far the
robots walk on level ground without a map; ``scripts/train.py`` is the PPO trainer.
"""

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch
from torch.utils.tensorboard import SummaryWriter

from sole2.firstorder import TrainCfg, Trainer, flat_env_cfg, sim_reward
from sole2.task import WalkEnv


def _git(*args: str) -> str:
    here = Path(__file__).parent
    return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--iterations", type=int, default=6000)
    p.add_argument("--robots", type=int, default=TrainCfg.robots)
    p.add_argument("--dream-size", type=int, default=TrainCfg.dream_size)
    p.add_argument("--resume")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=500)
    a = p.parse_args()
    out = Path("outputs/model_runs") / a.name
    if out.exists() and not a.resume:
        raise SystemExit(f"{out} exists; choose another name or pass --resume")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = TrainCfg(robots=a.robots, dream_size=a.dream_size)
    env_cfg = flat_env_cfg(cfg.robots)
    env_cfg.seed = a.seed
    trainer = Trainer(WalkEnv(env_cfg, "cuda:0"), cfg)
    if a.resume:
        trainer.load(a.resume)
    about = {"commit": _git("rev-parse", "HEAD"), "changed": _git("status", "--porcelain"),
             "resumed": a.resume, "seed": a.seed, **asdict(cfg)}  # fmt: skip
    (out / f"about_{trainer.iteration}.json").write_text(json.dumps(about, indent=1))
    writer, sums, count, began = SummaryWriter(out), {}, 0, time.time()
    while trainer.iteration < a.iterations:
        for k, v in trainer.iterate().items():
            sums[k] = sums.get(k, 0) + v
        count += 1
        it = trainer.iteration
        if it % 50 == 0:
            log = {k: float(v) / count for k, v in sums.items()}
            log["sim/reward"] = sim_reward(log)
            log["time/iteration_s"] = (time.time() - began) / count
            log |= {f"model/{k}": v for k, v in trainer.drift().items()}
            for k, v in log.items():
                writer.add_scalar(k, v, it)
            shown = ("sim/reward", "sim/velocity", "sim/turning", "sim/fell", "dream/reward",
                     "dream/survival", "dream/gradient", "dream/critic", "model/loss",
                     "model/drift_pos_cm", "model/drift_joint_rad", "time/iteration_s")  # fmt: skip
            print(it, *(f"{k.split('/', 1)[1] if 'dream/r' not in k else k}={log[k]:.3g}"
                        for k in shown if k in log), flush=True)  # fmt: skip
            if not all(map(lambda v: v == v, log.values())):
                raise SystemExit("not a number in the log; stopping")
            sums, count, began = {}, 0, time.time()
        if it % a.save_every == 0 or it == a.iterations:
            trainer.save(out / f"model_{it}.pt")
    writer.close()


if __name__ == "__main__":
    main()
