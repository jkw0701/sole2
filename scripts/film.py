"""Films of walks: the robot on its ground, and what it sees of it.

``Notes`` writes down a walk of scripts/sim2sim.py and ``film`` draws it: many walks side by side,
or one after the other together with the encoder's map and the pictures of the sensors.
"""

import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import zoom

from sole2 import terrain
from sole2.maps import NX, NY, RES, X0, Y0
from sole2.mjrobot import DT, RAYS_EVERY, SWEEP_EVERY
from sole2.robot import robot_cfg
from sole2.walk import STANDING

W, H, FPS = 480, 360, 25
FONT = ImageFont.load_default(size=18)
SMALL = ImageFont.load_default(size=15)

GOOD, BAD = (20, 130, 60), (200, 30, 40)

EVERY = round(1 / FPS / DT)
"""Simulation steps from one picture to the next."""
THIN = 10
"""Every so many of the LiDAR's rays are drawn."""
WIDE, TALL, SIDE, UPPER = 1280, 720, 480, 400
"""Size of a picture with the sensors, width of its right column and height of the map there."""
FINE = 3
"""Points of the drawn surface per cell of the map, along each side."""
LOWEST, SPAN = -1.0, 2.0
"""Heights (m) from the stance level that the surface can show."""
FAILS, UNSURE, HOLDS, STEEP = (
    np.array(c, dtype=float) for c in ((222, 62, 84), (236, 226, 214), (40, 168, 138), (150, 156, 160))
)  # fmt: skip


class Notes:
    """What a film shows of a walk: the robot, the map it walks by and its sensors' pictures."""

    def __init__(self):
        self.frames: list[dict] = []
        self.scans: dict[int, tuple] = {}
        self.points: list[np.ndarray] = []

    def add(self, k: int, data, eyes, robot, taken: int, depth) -> None:
        """Step ``k`` of the simulation; the map in use was scanned at step ``taken``."""
        if k % SWEEP_EVERY == 0:
            at, heading = eyes.pose(data)
            self.scans[k] = (*at, heading)
        if k % RAYS_EVERY == 0 and eyes.cloud:
            (pos, rot), body = eyes.mounts["lidar_mount"], data.xmat[eyes.torso].reshape(3, 3)
            points = eyes.cloud[-1][::THIN]
            points = pos + points[points.any(1)] @ rot.T
            self.points.append((data.xpos[eyes.torso] + points @ body.T).astype(np.float32))
        if k % EVERY == EVERY - 1:
            self.frames.append({
                "qpos": data.qpos.copy(), "scan": self.scans[taken], "height": robot.map[0, 0].copy(),
                "hold": robot.map[0, 3].copy(), "lookups": robot.lookups.copy(), "depth": depth,
                "points": len(self.points),
            })  # fmt: skip


def scene(
    heights: np.ndarray, robot: mujoco.MjSpec, centre, size: tuple[int, int] = (W, H)
) -> mujoco.MjModel:
    """The robot on one tile, for pictures only."""
    spec = robot
    low, high = float(heights.min()), float(heights.max())
    span = max(high - low, 1e-3)
    n = heights.shape[0]
    half = 0.5 * (n - 1) * terrain.CELL
    spec.add_hfield(
        name="tile", nrow=n, ncol=n, size=[half, half, span, 0.1],
        userdata=((heights.T - low) / span).flatten(),
    )  # fmt: skip
    spec.add_texture(
        name="stone", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.86, 0.87, 0.88], rgb2=[0.78, 0.79, 0.81], width=300, height=300,
    )  # fmt: skip
    material = spec.add_material(name="stone", texrepeat=[16, 16], specular=0.0)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "stone"
    spec.worldbody.add_geom(
        name="tile", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="tile", material="stone",
        pos=[centre[0], centre[1], low],
    )  # fmt: skip
    _look(spec, size)
    return spec.compile()


def _look(spec: mujoco.MjSpec, size: tuple[int, int]) -> None:
    """Size of the pictures, a light sky and the light."""
    spec.visual.global_.offwidth, spec.visual.global_.offheight = size
    spec.visual.headlight.ambient = [0.42] * 3
    spec.visual.headlight.diffuse = [0.2] * 3
    spec.visual.headlight.specular = [0.0] * 3
    spec.visual.quality.shadowsize = 4096
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.85, 0.88], rgb2=[0.93, 0.94, 0.94], width=128, height=768,
    )  # fmt: skip
    spec.worldbody.add_light(name="lamp", diffuse=[0.45] * 3, specular=[0.1] * 3, cutoff=70)


def place(model: mujoco.MjModel, data: mujoco.MjData, pose: np.ndarray) -> None:
    """The robot in this pose, with the lamp above it."""
    data.qpos[:] = pose
    lamp, over = model.light("lamp").id, np.array([-1.5, -1.0, 4.0])
    model.light_pos[lamp], model.light_dir[lamp] = pose[:3] + over, -over / np.linalg.norm(over)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)


def label(image: Image.Image, text: str, at=(8, 6), colour=(25, 28, 32), font=FONT) -> None:
    """Dark letters on a light patch."""
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = draw.textbbox(at, text, font=font)
    draw.rounded_rectangle((x0 - 5, y0 - 4, x1 + 5, y1 + 4), 4, fill=(250, 250, 250))
    draw.text(at, text, fill=colour, font=font)


def write(path: str, pictures: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(path, pictures, fps=FPS, crf=27)
    print("written", path)


def side_by_side(pictures: list[np.ndarray]) -> np.ndarray:
    """Films of the same length in rows of three."""
    while len(pictures) % 3:
        pictures.append(np.zeros_like(pictures[0]))
    rows = [np.concatenate(pictures[k : k + 3], 2) for k in range(0, len(pictures), 3)]
    return np.concatenate(rows, 1)


def arrow(scene: mujoco.MjvScene, qpos: np.ndarray, asked) -> None:
    """Where the sticks point: an arrow over the head, bent by the turning they ask for."""
    way = np.arctan2(asked[1], asked[0]) + _heading(qpos) + 0.8 * asked[2]
    size = max(np.hypot(*asked[:2]), 0.5 * abs(asked[2]))
    start = qpos[:3] + [0, 0, 0.75]
    end = start + 1.2 * size * np.array([np.cos(way), np.sin(way), 0])
    g = scene.geoms[scene.ngeom]
    blue = np.array([0.2, 0.5, 1.0, 1.0], dtype=np.float32)
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), blue)  # fmt: skip
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, start, end)
    scene.ngeom += 1


def film(path: str, clips: list[dict], sensors: bool = False) -> None:
    """Walks that ``Notes`` has written down. The last picture of each stays, with its end."""
    if sensors:
        write(path, np.concatenate([_with_sensors(clip) for clip in clips]))
        return
    films = [_walk(clip, (W, H)) for clip in clips]
    longest = max(len(f) for f in films) + FPS
    write(path, side_by_side([_hold_last(f, longest) for f in films]))


def _hold_last(pictures: np.ndarray, length: int) -> np.ndarray:
    return np.concatenate([pictures, np.repeat(pictures[-1:], length - len(pictures), 0)])


def _walk(clip: dict, size: tuple[int, int], discs: bool = False) -> np.ndarray:
    """The robot on its ground, from the side; ``discs`` marks where it plans to step."""
    model = scene(clip["heights"], robot_cfg().build().spec, clip["centre"], size)
    data, renderer, shots = mujoco.MjData(model), mujoco.Renderer(model, size[1], size[0]), []
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.2, -22, clip["facing"] + 50
    for frame in clip["frames"]:
        pose = frame["qpos"]
        place(model, data, pose)
        cam.lookat[:] = [pose[0], pose[1], pose[2] - 0.25]
        renderer.update_scene(data, cam)
        arrow(renderer.scene, pose, clip["asked"])
        if discs:
            spots = _to_world(frame["lookups"], frame["scan"])
            _discs(renderer.scene, frame, np.c_[spots, _ground(clip, spots)])
        image = Image.fromarray(renderer.render())
        label(image, clip["title"])
        shots.append(np.asarray(image))
    renderer.close()
    label(image, clip["end"], (size[0] - 56, 6), GOOD if clip["end"] == "done" else BAD)
    return np.stack([*shots, np.asarray(image)])


def _with_sensors(clip: dict) -> np.ndarray:
    """The walk on the left; on the right the encoder's map and what it is made from."""
    left = _walk(clip, (WIDE - SIDE, TALL), discs=True)
    out = np.zeros((len(clip["frames"]) + FPS, TALL, WIDE, 3), dtype=np.uint8)
    out[:, :, : WIDE - SIDE] = _hold_last(left, len(out))
    maps = _maps(clip)
    for k, frame in enumerate(clip["frames"]):
        out[k, :UPPER, WIDE - SIDE :] = maps[k]
        out[k, UPPER:, WIDE - SIDE :] = _sensors(clip, frame)
    out[len(maps) :, :, WIDE - SIDE :] = out[len(maps) - 1, :, WIDE - SIDE :]
    return out


def _maps(clip: dict) -> list[np.ndarray]:
    """The encoder's map as a surface around the robot, seen from behind it.

    Its height is the height that the encoder predicts, its colour the probability that a foot
    would hold there. Steep places are grey: they are the sides of something.
    """
    spec, (nx, ny) = robot_cfg().build().spec, (NX * FINE, NY * FINE)
    half = [0.5 * (n - 1) * RES for n in (NX, NY)]
    spec.add_hfield(name="map", nrow=ny, ncol=nx, size=[*half, SPAN, 0.02],
                    userdata=np.linspace(0, 1, nx * ny))  # fmt: skip
    spec.add_texture(
        name="map", type=mujoco.mjtTexture.mjTEXTURE_2D, width=nx, height=ny,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[1, 1, 1], rgb2=[1, 1, 1],
    )  # fmt: skip
    material = spec.add_material(name="map", texuniform=False, texrepeat=[1, 1], specular=0.0)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "map"
    body = spec.worldbody.add_body(name="map", mocap=True)
    body.add_geom(name="map", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="map", material="map",
                  pos=[X0 + 0.5 * NX * RES, Y0 + 0.5 * NY * RES, LOWEST])  # fmt: skip
    _look(spec, (SIDE, UPPER))
    model = spec.compile()
    field, texture = model.hfield("map").id, model.texture("map").id
    texels = slice(model.tex_adr[texture], model.tex_adr[texture] + nx * ny * 3)
    data, renderer, shots = mujoco.MjData(model), mujoco.Renderer(model, UPPER, SIDE), []
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.2, -45, clip["facing"] - 20
    shown = None
    for frame in clip["frames"]:
        x, y, z, yaw = frame["scan"]
        height = zoom(frame["height"], FINE, order=1)
        if shown != frame["scan"]:
            shown = frame["scan"]
            level = np.clip((height - LOWEST) / SPAN, 0, 1)
            model.hfield_data[:] = level.T.flatten()
            model.tex_data[texels] = _colours(height, zoom(frame["hold"], FINE, order=1))
            renderer._gl_context.make_current()
            mujoco.mjr_uploadHField(model, renderer._mjr_context, field)
            mujoco.mjr_uploadTexture(model, renderer._mjr_context, texture)
        data.mocap_pos[0] = [x, y, z - STANDING]
        data.mocap_quat[0] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        place(model, data, frame["qpos"])
        ahead = np.array([math.cos(yaw), math.sin(yaw)])
        cam.lookat[:] = [*(frame["qpos"][:2] + 0.2 * ahead), z - STANDING + 0.2]
        renderer.update_scene(data, cam)
        spots = frame["lookups"]
        cells = ((spots - [X0, Y0]) / RES - 0.5).round().astype(int).clip(0, [NX - 1, NY - 1])
        at = z - STANDING + frame["height"][cells[:, 0], cells[:, 1]]
        _discs(renderer.scene, frame, np.c_[_to_world(spots, frame["scan"]), at])
        image = Image.fromarray(renderer.render())
        label(image, "SOLE encoder: heights and footholds")
        shots.append(np.asarray(image))
    renderer.close()
    return shots


def _colours(height: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """The texture of a map: red where a foot would fail, green where it would hold."""
    p = hold[..., None].clip(0, 1)
    colour = np.where(p < 0.5, FAILS + 2 * p * (UNSURE - FAILS), 0.0)
    colour = np.where(p >= 0.5, UNSURE + (2 * p - 1) * (HOLDS - UNSURE), colour)
    slope = np.hypot(*np.gradient(height, RES / FINE))[..., None]
    side = ((slope - 1.0) / 1.0).clip(0, 1)
    colour = (1 - side) * colour + side * STEEP
    return colour[:, ::-1].transpose(1, 0, 2).astype(np.uint8).flatten()  # y runs the other way


def _sensors(clip: dict, frame: dict) -> np.ndarray:
    """The depth picture, the LiDAR's points of the last second and what the colours mean."""
    image = Image.new("RGB", (SIDE, TALL - UPPER), (24, 26, 30))
    draw = ImageDraw.Draw(image)
    if frame["depth"] is not None:
        z = frame["depth"]
        near = mediapy.to_rgb(z, vmin=0.2, vmax=3.0, cmap="inferno_r")
        near = (255 * np.where(z[..., None] > 0, near, 0)).astype(np.uint8)
        image.paste(Image.fromarray(near).resize((256, 160), Image.Resampling.NEAREST), (0, 0))
    label(image, "depth camera", font=SMALL)

    # The points from above, with the robot looking up the picture, 100 pixels per metre.
    left, scale, feet = 260, 90.0, 215
    pose, first = frame["qpos"], max(frame["points"] - round(1.0 / DT / RAYS_EVERY), 0)
    points = np.concatenate(clip["points"][first : frame["points"]] or [np.zeros((0, 3))])
    points = points[_on_ground(clip, points)]
    c, s = math.cos(_heading(pose)), math.sin(_heading(pose))
    d = points[:, :2] - pose[:2]
    u = left + (SIDE - left) / 2 - scale * (c * d[:, 1] - s * d[:, 0])
    v = feet - scale * (c * d[:, 0] + s * d[:, 1])
    pixels = np.asarray(image).copy()
    pixels[:, left:] = 244
    seen = (u >= left) & (u < SIDE - 1) & (v >= 0) & (v < TALL - UPPER - 1)
    level = ((points[seen, 2] - frame["scan"][2] + STANDING + 0.6) / 1.0).clip(0, 1)[:, None]
    colour = (1 - level) * [92, 60, 120] + level * [240, 160, 30]
    u, v = u[seen].astype(int), v[seen].astype(int)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        pixels[v + dv, u + du] = colour
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    middle = left + (SIDE - left) / 2
    draw.polygon([(middle, feet - 13), (middle - 8, feet + 9), (middle, feet + 4),
                  (middle + 8, feet + 9)], fill=(20, 20, 20))  # fmt: skip
    label(image, "LiDAR, last 1 s", (left + 8, 6), font=SMALL)

    draw.text((8, 176), "probability that a foot holds", fill=(230, 230, 230), font=SMALL)
    ramp = np.linspace(0, 1, 240)[None].repeat(14, 0)
    bar = _colours(np.zeros((240, 14)), ramp.T).reshape(14, 240, 3)
    image.paste(Image.fromarray(bar.astype(np.uint8)), (8, 200))
    draw.text((8, 218), "0", fill=(230, 230, 230), font=SMALL)
    draw.text((240, 218), "1", fill=(230, 230, 230), font=SMALL)
    draw.text((8, 246), "grey: steep sides", fill=(230, 230, 230), font=SMALL)
    draw.text((8, 268), "discs: planned footholds,", fill=(230, 230, 230), font=SMALL)
    draw.text((8, 288), "next (large), then (small)", fill=(230, 230, 230), font=SMALL)
    return np.asarray(image)


def _discs(scene: mujoco.MjvScene, frame: dict, places: np.ndarray) -> None:
    """The policy's lookups, in the colour of the map there: the next step of each foot, large,
    and the one after that, small."""
    spots = frame["lookups"]
    cells = ((spots - [X0, Y0]) / RES - 0.5).round().astype(int).clip(0, [NX - 1, NY - 1])
    hold = frame["hold"][cells[:, 0], cells[:, 1]]
    for k, (place, p) in enumerate(zip(places, hold, strict=True)):
        colour = (
            UNSURE + (2 * p - 1) * ((HOLDS if p > 0.5 else 2 * UNSURE - FAILS) - UNSURE)
        ) / 255
        for radius, rgb, up in ((1.25, np.zeros(3), 0.008), (1.0, colour, 0.012)):
            g = scene.geoms[scene.ngeom]
            size = [radius * (0.045 if k < 2 else 0.028), 0.003, 0]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, size, place + [0, 0, up],
                                np.eye(3).flatten(), np.array([*rgb, 1.0], dtype=np.float32))  # fmt: skip
            scene.ngeom += 1


def _heading(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _to_world(points: np.ndarray, scan: tuple) -> np.ndarray:
    """Points (n, 2) of a map to the world."""
    c, s = math.cos(scan[3]), math.sin(scan[3])
    return np.array(scan[:2]) + points @ np.array([[c, s], [-s, c]])


def _cells(clip: dict, points: np.ndarray) -> np.ndarray:
    """The tile's grid points (n, 2) next to world points."""
    n = len(clip["heights"])
    at = (points[:, :2] - np.asarray(clip["centre"])[:2]) / terrain.CELL + 0.5 * (n - 1)
    return at.round().astype(int).clip(1, n - 2)


def _ground(clip: dict, points: np.ndarray) -> np.ndarray:
    i, j = _cells(clip, points).T
    return clip["heights"][i, j]


def _on_ground(clip: dict, points: np.ndarray) -> np.ndarray:
    """Which LiDAR points lie on the ground and not on the robot."""
    i, j = _cells(clip, points).T
    around = [clip["heights"][i + a, j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return points[:, 2] < np.max(around, 0) + 0.06
