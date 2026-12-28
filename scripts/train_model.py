"""Train a walking policy through a learned model of the robot, as the paper does.

Usage: python scripts/train_model.py NAME [--encoder ENCODER.pt] [--iterations N] [--robots N]
       [--resume CHECKPOINT]
With an encoder the robots learn the 21 training kinds with its maps, from the first iteration
on; without one they walk on level ground and see nothing. Logs and checkpoints go to
outputs/model_runs/NAME, with the commit that made them. ``scripts/train.py`` is the PPO trainer.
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

from sole2.firstorder import TrainCfg, Trainer, flat_env_cfg, sim_reward, terrain_env_cfg
from sole2.task import WalkEnv


def _git(*args: str) -> str:
    here = Path(__file__).parent
    return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--encoder")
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
    cfg = TrainCfg(encoder=a.encoder, iterations=a.iterations, robots=a.robots,
                   dream_size=a.dream_size)  # fmt: skip
    env_cfg = terrain_env_cfg(a.robots, a.encoder) if a.encoder else flat_env_cfg(a.robots)
    env_cfg.seed = a.seed
    trainer = Trainer(WalkEnv(env_cfg, "cuda:0"), cfg)
    if a.resume:
        trainer.load(a.resume)
    about = {"commit": _git("rev-parse", "HEAD"), "changed": _git("status", "--porcelain"),
             "resumed": a.resume, "seed": a.seed, **asdict(cfg)}  # fmt: skip
    (out / f"about_{trainer.iteration}.json").write_text(json.dumps(about, indent=1))
    writer, sums, began = SummaryWriter(out), {}, time.time()
    while trainer.iteration < a.iterations:
        for k, v in trainer.iterate().items():
            total, count = sums.get(k, (0, 0))
            sums[k] = total + v, count + 1
        it = trainer.iteration
        if it % 50 == 0:
            log = {k: float(total) / count for k, (total, count) in sums.items()}
            log["sim/reward"] = sim_reward(log)
            log["time/iteration_s"] = (time.time() - began) / 50
            log |= {f"model/{k}": v for k, v in trainer.drift().items()}
            for k, v in log.items():
                writer.add_scalar(k, v, it)
            shown = ("sim/reward", "sim/velocity", "sim/turning", "sim/fell", "dream/reward",
                     "dream/survival", "dream/gradient", "dream/critic", "model/loss",
                     "model/drift_pos_cm", "dream/landing", "sim/contact", "sim/stalled", "sim/flight",
                     "Walk/success_first", "Walk/success_all", "Walk/open_levels", "time/iteration_s")  # fmt: skip
            print(it, *(f"{k.split('/', 1)[1] if 'dream/r' not in k else k}={log[k]:.3g}"
                        for k in shown if k in log), flush=True)  # fmt: skip
            if not all(map(lambda v: v == v, log.values())):
                raise SystemExit("not a number in the log; stopping")
            sums, began = {}, time.time()
        if it % a.save_every == 0 or it == a.iterations:
            trainer.save(out / f"model_{it}.pt")
    writer.close()


if __name__ == "__main__":
    main()
