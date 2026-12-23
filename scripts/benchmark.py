"""Evaluate a checkpoint on the 34 terrain kinds of the paper's benchmark (Sec. 4.1, Tab. 11).

Usage: python scripts/benchmark.py CHECKPOINT [--encoder ENCODER.pt] [--matched]
       [--speed 0.7] [--out NAME]
Levels 1, 3, 5, 7, 9 and 10, two unseen terrain seeds and 8 robots each: 3264 walks.
A walk succeeds when the robot moves 3.5 m along its commanded heading within 20 s
without falling. HARD is levels 9 and 10 of the 12 critical kinds.

As in the paper, all robots are the same (its Tab. 2 and 3) or, with ``--matched``, differ in
gains, torso mass and delay as in the training of AME-2.
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from sole2 import terrain
from sole2.task import WalkEnv, make_env_cfg, make_runner_cfg
from sole2.walk import WalkCfg

LEVELS, SEEDS, ROBOTS = (1, 3, 5, 7, 9, 10), (1000, 1001), 8


def bench_cfg(
    speed: float,
    kinds=terrain.ALL,
    levels=LEVELS,
    seeds=SEEDS,
    robots=ROBOTS,
    encoder=None,
    matched=False,
):
    walk = WalkCfg(
        names=kinds, levels=levels, seeds=seeds, speed=(speed, speed), encoder=encoder,
        roam_share=0.0, pause_share=0.0, stand_share=0.0, imu_error=0.0, hump_share=0.0,
        slowest_map=3, fixed=True,
    )  # fmt: skip
    cfg = make_env_cfg(len(kinds) * len(levels) * len(seeds) * robots, walk)
    ev = cfg.events
    del ev["push"], ev["schedule"], ev["torso_com"], ev["encoder_bias"]
    ev["friction"].params["ranges"] = (1.0, 1.0)
    if not matched:
        del ev["gains"], ev["torso_mass"]
    cfg.actions["joints"].lags = (0, 1) if matched else (0,)
    return cfg


def run(checkpoint: str, cfg) -> dict[str, np.ndarray]:
    env = RslRlVecEnvWrapper(WalkEnv(cfg, "cuda:0"))
    runner = MjlabOnPolicyRunner(env, asdict(make_runner_cfg(1, "bench")), None, "cuda:0")
    runner.load(checkpoint)
    policy = runner.get_inference_policy("cuda:0")
    walk, n = env.unwrapped.walk, env.num_envs
    first = torch.zeros(n, dtype=torch.bool, device="cuda")
    result = {k: torch.zeros(n, device="cuda") for k in ("ok", "progress", "seconds", "fell")}
    start = walk.reset

    def record_then_reset(ids: torch.Tensor) -> None:
        new = ids[~first[ids]]
        result["ok"][new] = walk.walked[new].float()
        result["progress"][new] = walk.progress[new]
        result["seconds"][new] = env.unwrapped.episode_length_buf[new] * 0.02
        result["fell"][new] = walk.fell[new].float()
        first[new] = True
        start(ids)

    walk.reset = record_then_reset
    obs, _ = env.reset()
    walk.reset = start
    first[:] = False
    walk.reset = record_then_reset
    with torch.inference_mode():
        for _ in range(1010):
            obs, _, _, _ = env.step(policy(obs))
            if bool(first.all()):
                break
    # Walks that have covered the distance may still be under way: they count.
    done = walk.walked & ~first
    result["ok"][done] = 1.0
    out = {k: v.cpu().numpy() for k, v in result.items()}
    out["kind"] = walk.tile_column[walk.tile].cpu().numpy()
    out["level"] = walk.tile_row[walk.tile].cpu().numpy()
    env.close()
    return out


def report(result: dict[str, np.ndarray], kinds, levels) -> dict:
    ok, kind, level = result["ok"], result["kind"], result["level"]
    table = np.array(
        [
            [ok[(kind == i) & (level == j)].mean() for j in range(len(levels))]
            for i in range(len(kinds))
        ]
    )
    critical = np.array([k in terrain.CRITICAL for k in kinds])
    hard = [j for j, v in enumerate(levels) if v >= 9]
    summary = {
        "all": float(table.mean()),
        "hard": float(table[critical][:, hard].mean()) if critical.any() and hard else None,
        "train": float(table[[k in terrain.TRAIN for k in kinds]].mean()),
        "held_out": float(table[[k in terrain.HELD_OUT for k in kinds]].mean()),
    }
    print(f"{'kind':20s}" + "".join(f"  L{v:<3d}" for v in levels) + "   mean")
    for i in np.argsort(table.mean(1)):
        mark = ("*" if critical[i] else " ") + ("h" if kinds[i] in terrain.HELD_OUT else " ")
        row = "".join(f"{100 * v:6.0f}" for v in table[i])
        print(f"{kinds[i]:18s}{mark}" + row + f"{100 * table[i].mean():7.1f}")
    print("(* critical, h held out)")
    print("  ".join(f"{k} {100 * v:.1f}" for k, v in summary.items() if v is not None))
    return {
        "summary": summary,
        "kinds": list(kinds),
        "levels": list(levels),
        "table": table.tolist(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--encoder")
    p.add_argument("--matched", action="store_true")
    p.add_argument("--speed", type=float, default=0.7)
    p.add_argument("--out")
    a = p.parse_args()
    torch.manual_seed(0)
    cfg = bench_cfg(a.speed, encoder=a.encoder, matched=a.matched)
    out = report(run(a.checkpoint, cfg), terrain.ALL, LEVELS)
    path = Path("outputs/bench") / f"{a.out or Path(a.checkpoint).parent.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**out, **vars(a)}, indent=1))
    print("written", path)


if __name__ == "__main__":
    main()
