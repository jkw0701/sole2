"""How well does a policy walk on level ground? For both trainers.

Usage: python scripts/check_flat.py CHECKPOINT [--film OUT.mp4] [--seed 1]
CHECKPOINT comes from scripts/train_model.py or from scripts/train.py (PPO). 1536 robots stand,
walk ahead at 0.3 to 1.0 m/s, or follow sticks that change, for up to 12 s or 3.75 m, with the
errors, delays and pushes (up to 200 N) of the training. Rewards do not tell a policy that
shuffles from one that steps, so this measures the steps themselves.
"""

import argparse
import os
from dataclasses import asdict

os.environ.setdefault("MUJOCO_GL", "egl")

import film
import mujoco
import numpy as np
import torch
from film import FPS, H, W
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from sole2 import terrain
from sole2.firstorder import Walker, grow_pushes
from sole2.robot import robot_cfg
from sole2.task import WalkEnv, make_env_cfg, make_runner_cfg
from sole2.walk import WalkCfg

ASKS = (("stand", 0.0), ("0.3 m/s", 0.3), ("0.5 m/s", 0.5), ("0.7 m/s", 0.7), ("1.0 m/s", 1.0),
        ("sticks", None))  # fmt: skip
EACH = 256
SECONDS = 12


def load(path: str, env: RslRlVecEnvWrapper):
    d = torch.load(path, map_location="cuda", weights_only=False)
    if "actor_state_dict" in d:
        runner = MjlabOnPolicyRunner(env, asdict(make_runner_cfg(1, "check")), None, "cuda:0")
        runner.load(path)
        return runner.get_inference_policy("cuda:0")
    actor = Walker(tuple(d["cfg"]["actor"])).cuda().eval()
    actor.load_state_dict(d["actor"])
    walk = env.unwrapped.walk
    return lambda obs: actor(torch.cat([obs["proprio"], walk.command], -1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--film")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    walk = WalkCfg(names=("flat",), levels=(1,), roam_share=0.0, pause_share=0.0, stand_share=0.0,
                   hump_share=0.0, pushes=((0, 1.0), (1, 1.0)),
                   aside=((0, 0.0), (1, 0.0)))  # fmt: skip
    cfg = make_env_cfg(EACH * len(ASKS), walk)
    cfg.rewards, cfg.seed = {}, a.seed
    cfg.events["schedule"].func = grow_pushes
    env = RslRlVecEnvWrapper(WalkEnv(cfg, "cuda:0"))
    raw, w = env.unwrapped, env.unwrapped.walk
    policy, d = load(a.checkpoint, env), raw.scene["robot"].data
    obs, _ = env.reset()
    group = torch.arange(raw.num_envs, device="cuda") // EACH
    for i, (_, speed) in enumerate(ASKS):
        w.speed[group == i] = speed or 0.0
    w.pause[group == 0] = torch.tensor([0.0, 1e6], device="cuda")
    w.roam[:] = group == len(ASKS) - 1
    n, dev = raw.num_envs, "cuda"
    zeros = lambda: torch.zeros(n, device=dev)  # noqa: E731
    going, fell, steps, off, moved, turned = ~zeros().bool(), zeros().bool(), *(
        zeros() for _ in range(4))  # fmt: skip
    forward, slip, lift = zeros(), zeros(), torch.zeros(n, 2, device=dev)
    lifts, strides, frames, start = [], [], [], d.root_link_pos_w[:, :2].clone()
    with torch.inference_mode():
        w._seen = None  # the commands above came after the reset's observations
        obs = env.get_observations()
        for t in range(SECONDS * 50):
            if t % (50 // FPS) == 0 and a.film:
                shown = torch.arange(len(ASKS), device=dev) * EACH
                q = torch.cat([d.root_link_pose_w, d.joint_pos], -1)[shown]
                frames.append((q.cpu().numpy(), going[shown].cpu().numpy()))
            command = w.command.clone()
            obs, _, done, _ = env.step(policy(obs))
            fell |= going & done.bool() & w.fell
            going &= ~done.bool()
            late = going & (t >= 50)
            c, s = torch.cos(d.heading_w), torch.sin(d.heading_w)
            v = d.root_link_lin_vel_w
            v = torch.stack([c * v[:, 0] + s * v[:, 1], c * v[:, 1] - s * v[:, 0]], -1)
            steps += late
            forward += late * v[:, 0]
            off += late * (v - command[:, :2]).norm(dim=-1)
            turned += late * command[:, 2].abs()
            slip += late * (w.sole_vel[..., :2].norm(dim=-1) * w.on).sum(-1)
            moved = torch.where(going, (d.root_link_pos_w[:, :2] - start).norm(dim=-1), moved)
            landed = w.touchdown & late[:, None]
            for i in range(1, len(ASKS)):
                hit = landed & (group == i)[:, None]
                lifts.append((i, lift[hit]))
                strides.append((i, w.lead[hit]))
            lift = torch.where(w.on, 0.0, torch.maximum(lift, w.clearance))
    print(a.checkpoint)
    for i, (name, speed) in enumerate(ASKS):
        g = group == i
        some = steps[g].sum().clamp(min=1)
        mean = lambda x, g=g, some=some: float(x[g].sum() / some)  # noqa: E731
        line = f"{name:8s} fell {100 * float(fell[g].float().mean()):5.1f}%"
        if speed == 0:
            far = moved[g].median(), (moved[g] > 0.5).float().mean()
            print(line, f" moved {100 * float(far[0]):.0f} cm (median), "
                  f"over 0.5 m {100 * float(far[1]):.1f}%")  # fmt: skip
            continue
        up = torch.cat([x for k, x in lifts if k == i])
        ahead = torch.cat([x for k, x in strides if k == i])
        rate = len(up) / float(some) * 50
        print(line, f" ahead {mean(forward):.2f} m/s, error {mean(off):.2f} m/s,"
              f" heading {np.degrees(mean(turned)):.1f} deg, steps/s {rate:.1f},"
              f" lift {100 * float(up.median()):.1f} cm, step {100 * float(ahead.median()):.0f} cm,"
              f" slip {mean(slip):.3f} m/s")  # fmt: skip
    if a.film:
        make_film(a.film, frames)
    env.close()


def make_film(path: str, frames) -> None:
    pictures = []
    for i, (name, _) in enumerate(ASKS):
        heights = np.zeros((terrain.N, terrain.N), dtype=np.float32)
        model = film.scene(heights, robot_cfg().build().spec, np.zeros(2))
        data, renderer = mujoco.MjData(model), mujoco.Renderer(model, H, W)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation = 3.0, -15
        first, shots = frames[0][0][i].copy(), []
        yaw = np.arctan2(2 * (first[3] * first[6] + first[4] * first[5]),
                         1 - 2 * (first[5] ** 2 + first[6] ** 2))  # fmt: skip
        cam.azimuth = float(np.degrees(yaw)) + 60
        for q, going in frames:
            if going[i] or not shots:
                q = q[i].copy()
                q[:2] -= first[:2]
                film.place(model, data, q)
                cam.lookat[:] = [q[0], q[1], q[2] - 0.2]
                renderer.update_scene(data, cam)
                image = film.Image.fromarray(renderer.render())
                film.label(image, name)
                shots.append(np.asarray(image))
            else:
                shots.append(shots[-1])
        renderer.close()
        pictures.append(np.stack(shots))
    film.write(path, film.side_by_side(pictures))


if __name__ == "__main__":
    main()
