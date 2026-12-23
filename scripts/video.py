"""Film the policy on chosen terrain.

Usage: python scripts/video.py CHECKPOINT OUT.mp4 [--kinds stairs_up,stones] [--level 5]
       [--speed 0.7] [--encoder ENCODER.pt] [--seconds 12] [--tour] [--ways 0]
One robot per kind, side by side in rows of three. The picture of a robot stops when it has
crossed its tile ("done") or fallen ("fell"). Green and red marks show the map's
probability that a foot would hold there, at the policy's lookups for its next steps.

With ``--ways 180,90`` the robots walk in other directions than ahead, by turns: degrees to the
left. With ``--tour`` all robots follow the same sticks, one after the other (sole2.sticks.TOUR). A
blue arrow shows where they are asked to go.
"""

import argparse
import math
from dataclasses import asdict

import film
import mujoco
import numpy as np
import torch
from benchmark import bench_cfg
from film import FPS, H, W
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from PIL import Image

from sole2 import terrain
from sole2.maps import to_world
from sole2.robot import robot_cfg
from sole2.sticks import LEG, TOUR
from sole2.task import WalkEnv, make_runner_cfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--kinds", default="flat,stairs_up,stairs_down,stones,gaps,hurdles")
    p.add_argument("--level", type=int, default=5)
    p.add_argument("--speed", type=float, default=0.7)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--encoder")
    p.add_argument("--tour", action="store_true")
    p.add_argument("--ways", default="0")
    a = p.parse_args()
    a.seconds = LEG * len(TOUR) if a.tour else a.seconds
    kinds = tuple(a.kinds.split(","))
    ways = [math.radians(float(way)) for way in a.ways.split(",")]
    ways = [ways[i % len(ways)] for i in range(len(kinds))]
    asks = [(a.speed * math.cos(way), a.speed * math.sin(way), 0.0) for way in ways]
    aside = any(ways) and not a.tour
    torch.manual_seed(0)
    cfg = bench_cfg(a.speed, kinds, (a.level,), (1000,), 1)
    cfg.walk.encoder = a.encoder
    cfg.episode_length_s = max(cfg.episode_length_s, a.seconds + 1)
    env = RslRlVecEnvWrapper(WalkEnv(cfg, "cuda:0"))
    raw, walk = env.unwrapped, env.unwrapped.walk
    runner = MjlabOnPolicyRunner(env, asdict(make_runner_cfg(1, "video")), None, "cuda:0")
    runner.load(a.checkpoint)
    policy = runner.get_inference_policy("cuda:0")
    robot, frames = raw.scene["robot"], []
    obs, _ = env.reset()
    ended, fell = np.zeros(len(kinds), dtype=bool), np.zeros(len(kinds), dtype=bool)
    walk.roam[:], walk.next_drift[:] = a.tour or aside, 1e9
    facing = np.degrees(walk.heading.cpu().numpy())
    asked = [name for name, _, _ in TOUR for _ in range(round(LEG * 50))]
    with torch.inference_mode():
        for step in range(int(a.seconds * 50)):
            if a.tour:
                walk.drift[:] = torch.tensor(TOUR[int(step / (LEG * 50))][2], device="cuda")
            elif aside:
                walk.drift[:] = torch.tensor(asks, device="cuda")
            if step % (50 // FPS) == 0:
                spots = to_world(walk.lookups[:, :2], walk.maps.pose)
                qpos = torch.cat([robot.data.root_link_pose_w, robot.data.joint_pos], -1)
                hold = walk.maps.hold(walk.lookups[:, :2])
                frames.append(
                    [x.cpu().numpy() for x in (qpos, spots, walk.grid.sample(spots), hold)]
                    + [ended.copy()]
                )
            obs, _, done, _ = env.step(policy(obs))
            new = done.bool().cpu().numpy() & ~ended
            ended |= new
            fell |= new & walk.fell.cpu().numpy()

    pictures = []
    tile = walk.tile.cpu().numpy()
    for i, kind in enumerate(kinds):
        r, c = divmod(int(tile[i]), raw.tiles.kind.shape[1])
        centre = raw.tiles.centres[r, c]
        x = int(round((centre[0] - raw.tiles.x0) / terrain.CELL)) - terrain.N // 2
        y = int(round((centre[1] - raw.tiles.y0) / terrain.CELL)) - terrain.N // 2
        heights = raw.tiles.heights[x : x + terrain.N, y : y + terrain.N]
        model = film.scene(heights, robot_cfg().build().spec, centre)
        data, renderer = mujoco.MjData(model), mujoco.Renderer(model, H, W)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation = (3.6, -35) if a.tour else (3.2, -22)
        cam.azimuth = float(facing[i]) + (30 if a.tour else 50)  # of the first moment
        shots, stopped = [], None
        for shot, (qpos, spots, z, hold, over) in enumerate(frames):
            if over[i] and stopped is not None:
                if shots[-1] is not stopped:
                    last = Image.fromarray(stopped)
                    end = ("fell", film.BAD) if fell[i] else ("done", film.GOOD)
                    film.label(last, end[0], (W - 56, 6), end[1])
                    stopped = np.asarray(last)
                shots.append(stopped)
                continue
            film.place(model, data, qpos[i])
            cam.lookat[:] = [qpos[i][0], qpos[i][1], qpos[i][2] - 0.25]
            renderer.update_scene(data, cam)
            for k in range(2):
                g = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(
                    g, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0],
                    [spots[i, k, 0], spots[i, k, 1], z[i, k] + 0.02], np.eye(3).flatten(),
                    np.array([1 - hold[i, k], hold[i, k], 0.1, 0.9], dtype=np.float32),
                )  # fmt: skip
                renderer.scene.ngeom += 1
            title = f"{kind}  level {a.level}"
            if a.tour:
                k = shot * (50 // FPS)
                title += f"   {asked[k]}"
                film.arrow(renderer.scene, qpos[i], TOUR[int(k / (LEG * 50))][2])
            elif aside:
                film.arrow(renderer.scene, qpos[i], asks[i])
            image = Image.fromarray(renderer.render())
            film.label(image, title)
            shots.append(np.asarray(image))
            stopped = np.asarray(image)
        renderer.close()
        pictures.append(np.stack(shots))
    film.write(a.out, film.side_by_side(pictures))
    env.close()


if __name__ == "__main__":
    main()
