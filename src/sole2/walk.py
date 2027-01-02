"""State of the walking task: commands, footholds, map readings and curriculum.

One ``Walk`` serves all robots. The environment's reward, termination and
observation terms read it. It is brought up to date twice per control step:
``after_physics`` before rewards and terminations, ``observe`` before observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_euler_xyz, wrap_to_pi

from sole2 import terrain
from sole2.contact import RIM_POINTS, SOLE_RADIUS
from sole2.drops import FOOT_CENTRE
from sole2.gaze import FreeReader
from sole2.heightgrid import HeightGrid
from sole2.labels import LabelModel, TerrainLabel
from sole2.maps import ImitatedMap, MapReader, to_frame, to_world
from sole2.perception import EncodedMap
from sole2.policy import FRAME, HISTORY, LOOKUPS, Landings, QueryHead, Reader
from sole2.sticks import AHEAD, BACK, SIDE, fastest

STANDING = 0.76
"""Nominal pelvis height; the stance level is the pelvis height minus this."""
ROLLOUT = 24
"""Control steps per training iteration."""
SCAN_EVERY = 5
"""Control steps between two maps (10 Hz)."""
GOAL = 3.5
"""A walk succeeds after this many metres in the commanded direction."""
STRIDE = 0.4
"""Time constant (s) of the mean velocity: the pelvis sways and surges with every step."""
OPENS = 0.1
"""Share of walks that must succeed on a level before the next one opens. One bad foothold in
some ten ends a walk, so this is where one step in six fails: enough go well to learn from."""

RECORD = ("success", "seconds")
"""What is known of each direction, kind and level; the curriculum follows from it."""

WAYS = ("ahead", "ahead_aside", "sideways", "back_aside", "back")
"""Directions of travel, seen from the robot. Each has its own open levels."""
SECTORS = ((0, 0), (15, 75), (75, 105), (105, 165), (165, 180))
"""Degrees between them and straight ahead, to either side."""
SPLIT = (0.2, 0.3, 0.2, 0.3)
"""How the practice in other directions than ahead is divided between them."""
FAIR = 0.6
"""Where this share of the walks succeeds in every direction, an operator may send the robot."""

ORDINARY = ("flat", "rough", "slopes", "rubble", "ridges", "stairs_up", "stairs_down",
            "irregular_stairs", "random_stairs", "hurdles", "scatter")  # fmt: skip
"""Kinds without pits, where any direction of travel is fair."""
SYMMETRIC = ("flat", "rough", "slopes", "rubble", "stairs_up", "stairs_down",
             "irregular_stairs", "random_stairs")  # fmt: skip
"""Kinds on which an even gait is rewarded."""
STEADY = ("flat", "rough", "slopes", "rubble")
"""Kinds where no obstacle asks for momentum, so that haste is a fault."""
HIGH_STEPS = ("climb_up", "climb_down", "consecutive", "ame2_boxes", "ledges")
"""Kinds where stepping down half a metre is not a fall into a pit."""
CLIMBS = ("ledges",)
"""Kinds of training on which getting up is paid for, and trying is not punished as elsewhere. With the
rewards of the other kinds the policy learned to stop in front of steps above 0.45 m (run ``ledge1``):
the critic looks 2 s ahead, where a fall costs more than a rare success brings."""


def proprio_frame(spin, gravity, bend, speed, action) -> torch.Tensor:
    """One step of what the policy feels; ``bend`` is relative to the default posture."""
    return torch.cat([0.25 * spin, gravity, bend, 0.05 * speed, 0.25 * action], -1)


def with_errors(frame: torch.Tensor, imu_error: torch.Tensor) -> torch.Tensor:
    """Noise, and the gyroscope's (3) and the attitude's (2) errors of this walk."""
    size = torch.cat([frame.new_full((3,), 0.05), frame.new_full((3,), 0.05),
                      frame.new_full((29,), 0.01), frame.new_full((29,), 0.075),
                      frame.new_zeros(29)])  # fmt: skip
    lasting = torch.cat(
        [0.25 * imu_error[:, :3], imu_error[:, 3:], frame.new_zeros(len(frame), 88)], -1
    )
    return frame + size * (2 * torch.rand_like(frame) - 1) + lasting


@dataclass(kw_only=True)
class WalkCfg:
    names: tuple[str, ...] = terrain.TRAIN
    levels: tuple[int, ...] = tuple(range(1, terrain.HARDEST + 1))
    seeds: tuple[int, ...] = (0, 1, 2, 3)
    label_model: str = "outputs/labels/label_model.pt"
    speed: tuple[float, float] = (0.3, 1.0)
    roam_share: float = 0.035
    """Share of walks on ordinary ground with an operator's changing commands. They last three
    times as long as the others, so this is a tenth of the practice; 0.12 was a quarter of it."""
    aside: tuple[tuple[int, float], ...] = ((14199, 0.0), (14200, 0.5))
    """Share of the practice in other directions than ahead over training, on every kind of
    ground. Before, only the walks with an operator's commands had any."""
    hardest_aside: int = 7
    """Highest level for them: nobody should send a robot backwards up half a metre."""
    only_ahead: tuple[str, ...] = ("ledges",)
    """Kinds that are practised in no other direction, but for their first level."""
    focus: tuple[tuple[str, float], ...] = ()
    """(kind, how many times the usual share of the practice it gets)."""
    pause_share: float = 0.2
    """Share of walks in which the robot is told to stand for a while."""
    stand_share: float = 0.04
    """Share of walks in which it is told to stand from the first moment, for 3 to 20 s: that
    is how the policy takes over on the robot. This, too, is a tenth of the practice."""
    noise: bool = True
    """Errors in the map and the proprioception."""
    imu_error: float = 0.015
    """Standard deviation, between walks, of the constant errors of the attitude (rad) and the
    gyroscope (rad/s). Without them in training, robots that are told to stand walk off."""
    hump_share: float = 0.12
    """Share of walks in which points on the robot's own legs reach the map, where they look
    like a hump under the robot."""
    encoder: str | None = None
    """Encoder checkpoint: maps from simulated sensors instead of imitated ones."""
    expert: str | None = None
    """Checkpoint of a specialist for ``CLIMBS``: what it would read of the map is observed, too."""
    slowest_map: int = 4
    """Control steps, at most, from the end of a sweep until its map is ready. The paper's
    robot needs 46 ms and trains with up to 3 steps; without a GPU for the encoder it takes
    longer."""
    threshold: tuple[tuple[int, float], ...] = ((500, 0.0), (1500, 0.2), (5000, 0.5))
    """A touchdown rated below this ends the episode; (iteration, value) joined by lines."""
    threshold_aside: tuple[tuple[int, float], ...] = ((14200, 0.2), (18000, 0.2), (22000, 0.5))
    """The same for walks in other directions than ahead, but only on kinds with pits. The full
    limit from the start kept them on levels 1 and 2, where hardly any robot fell any more. On
    stairs robots that go backwards tread on the edges, mostly without falling: with any limit
    there they learned to stay away from the steps."""
    threshold_climb: tuple[tuple[int, float], ...] = ((22000, 0.2), (24000, 0.2), (27000, 0.5))
    """The same on ``CLIMBS``: at first most who get a foot up set it on the edge."""
    pushes: tuple[tuple[int, float], ...] = ((500, 0.0), (3000, 1.0))
    """Strength of the pushes over training, as a share of their full size."""
    symmetry: tuple[tuple[int, float], ...] = ((1500, 0.0), (3000, 1.0))
    """Weight of the gait symmetry term over training: it hinders the first steps."""
    alive: tuple[tuple[int, float], ...] = ((500, 4.0), (1500, 0.5))
    """Reward for not falling: at first it outweighs the penalties, or falling would pay. Later
    it would also pay to stop in front of an obstacle."""
    entropy: tuple[tuple[int, float], ...] = (
        (500, 0.005), (1500, 0.001), (9000, 0.001), (10000, 0.0),
        (14199, 0.0), (14200, 0.0005), (19000, 0.0005), (19500, 0.0),
    )  # fmt: skip
    """Reward for exploring. If it stays high once the robot walks, the noise in the actions
    spoils footholds, and its penalties leave little that a bad step could lose. At the end
    the noise still halves the success on the hardest ground, so nothing pays for it there."""
    step_size: tuple[tuple[int, float], ...] = (
        (12000, 0.01), (14199, 0.002), (14200, 0.01), (21500, 0.01), (22500, 0.002),
    )  # fmt: skip
    """How far one training iteration may move the policy (KL divergence). Steps that shrink
    during the fine-tuning settle a policy that gains on one kind what it loses on another."""
    precise: float = 0.0
    """What a bad step costs by how far it missed the nearest good spot, as a share of a fall. Ratings
    alone do not tell a foot that is 5 cm off from one that is far off: both are close to 0."""
    free_lookups: bool = False
    """Read the map as the paper does (``sole2.gaze``), for policies trained through a model."""
    landing_robots: int = 1024
    fixed: bool = False
    """Evaluation: robot i stays on tile i, commanded straight ahead; no touchdown limit."""


class Walk:
    def __init__(self, env, cfg: WalkCfg, grid: HeightGrid, tiles: terrain.TileSet):
        self.env, self.cfg, self.grid = env, cfg, grid
        n, dev = env.num_envs, env.device
        self.robot = env.scene["robot"]
        self.contact = env.scene["feet_ground_contact"]
        names = ("left_ankle_roll_link", "right_ankle_roll_link")
        self.feet = self.robot.find_bodies(names, preserve_order=True)[0]
        self.centre = torch.tensor(FOOT_CENTRE, device=dev)
        self.rim = torch.tensor(RIM_POINTS, device=dev)
        self.q0 = self.robot.data.default_joint_pos.clone()

        # Tiles.
        self.tile_centre = torch.tensor(tiles.centres.reshape(-1, 2), device=dev).float()
        kind = torch.tensor(tiles.kind.reshape(-1), device=dev)
        order = {terrain.NAMES.index(k): i for i, k in enumerate(cfg.names)}
        self.tile_column = torch.tensor([order[k] for k in kind.tolist()], device=dev)
        self.tile_row = torch.arange(len(cfg.seeds) * len(cfg.levels), device=dev)
        self.tile_row = self.tile_row.repeat_interleave(len(cfg.names)) % len(cfg.levels)
        self.ordinary, self.symmetric, self.high_steps, self.steady, self.climbs = (
            torch.tensor([k in group for k in cfg.names], device=dev)
            for group in (ORDINARY, SYMMETRIC, HIGH_STEPS, STEADY, CLIMBS)
        )
        # Of recent walks in each direction, on each kind and level: successes, mean duration.
        self.success = torch.zeros(len(WAYS), len(cfg.names), len(cfg.levels), device=dev)
        self.seconds = torch.full_like(self.success, 2.0)
        self.allowed = torch.ones_like(self.success, dtype=torch.bool)
        self.allowed[1:] = torch.tensor(cfg.levels, device=dev) <= cfg.hardest_aside
        self.allowed[1:, [k in cfg.only_ahead for k in cfg.names]] = False
        self.allowed[..., 0] = True
        self.sectors = torch.deg2rad(torch.tensor(SECTORS, device=dev, dtype=torch.float))
        self.tile = torch.arange(n, device=dev) % len(self.tile_centre)

        # Footholds.
        model = LabelModel.load(cfg.label_model, dev)
        self.label = TerrainLabel(model, grid)
        zeros = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
        self.sole, self.sole_vel, self.sole_yaw = zeros(2, 3), zeros(2, 3), zeros(2)
        self.on, self.touchdown, self.load = zeros(2).bool(), zeros(2).bool(), zeros(2)
        self.air, self.rest = zeros(2).long(), zeros(2).long()
        self.stance_z, self.ref, self.logit = zeros(2), zeros(2), zeros(2)
        self.clearance, self.lead, self.uneven = zeros(2), zeros(2), zeros()
        self.fell, self.bad_step, self.walked, self.left_tile = (zeros().bool() for _ in range(4))
        self.miss = zeros()  # of a bad step just made: 0 on a good spot, 1 if none is within 15 cm
        self.progress, self.frontier = zeros(), zeros()  # now, and the farthest so far
        self.top, self.rise = zeros(), zeros()  # highest pelvis so far, and what this step added

        # Commands.
        self.command, self.heading, self.start = zeros(3), zeros(), zeros(2)
        self.kind_of_way, self.way = zeros().long(), zeros()  # travel, to the left of the heading
        self.speed, self.roam, self.drift = zeros(), zeros().bool(), zeros(3)
        self.pause, self.stands = zeros(2), zeros().bool()
        self.next_drift = zeros()
        self.mean_vel = zeros(2)  # of the pelvis along and across its heading

        # What the policy sees.
        self.maps = MapReader(n, model, dev)
        if cfg.encoder:
            self.scanner = EncodedMap(
                env, grid, model, cfg.encoder, STANDING, cfg.noise, cfg.hump_share
            )
        else:
            self.scanner = ImitatedMap(grid, self.label.blurred, n, cfg.hump_share)
            self.scanner.noisy = cfg.noise
        self.phase = torch.randint(SCAN_EVERY, (n,), device=dev)
        self.pending, self.pending_z = zeros(3), zeros()
        self.due, self.scan_step, self.map_step = (zeros().long() for _ in range(3))
        self.history, self.imu_error = zeros(HISTORY, FRAME), zeros(5)
        self.reader = (FreeReader() if cfg.free_lookups else Reader()).to(dev)
        self.query = self.reader.query
        self.query_opt = torch.optim.Adam(self.query.parameters(), lr=5e-4)
        self.landings = None
        if not cfg.fixed:
            size = self.reader.query.size
            self.landings = Landings(min(cfg.landing_robots, n), 25, dev, size)
        self.proprio, self.reading = zeros(HISTORY * FRAME), None
        self.lookups = zeros(LOOKUPS, 2)
        self.expert_query, self.expert_reading = None, None
        if cfg.expert:
            self.expert_query = QueryHead().to(dev).requires_grad_(False)
            state = torch.load(cfg.expert, map_location=dev, weights_only=False)["walk"]["query"]
            self.expert_query.load_state_dict(state)
        self.mirror = None

        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self._physics_step, self._resets, self._seen = -1, 0, None

    # --- After the physics -----------------------------------------------------------

    def after_physics(self) -> None:
        """Contacts, footholds and falls after this control step."""
        if self._physics_step == self.env.common_step_counter:
            return
        self._physics_step = self.env.common_step_counter
        data = self.robot.data
        pos = data.body_link_pos_w[:, self.feet]
        rot = matrix_from_quat(data.body_link_quat_w[:, self.feet])
        arm = rot @ self.centre
        self.sole = pos + arm
        spin = data.body_link_ang_vel_w[:, self.feet]
        self.sole_vel = data.body_link_lin_vel_w[:, self.feet] + torch.linalg.cross(spin, arm)
        self.sole_yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
        rim = pos[:, :, None] + self.rim @ rot.transpose(-1, -2)
        self.clearance = (rim[..., 2] - SOLE_RADIUS - self.grid.sample(rim[..., :2])).amin(-1)

        self.on = self.contact.data.found > 0
        self.load = -self.contact.data.force[..., 2]  # the sensor reports foot on ground
        self.touchdown = self.on & (self.air >= 2)
        self.air = torch.where(self.on, 0, self.air + 1)
        self.rest = torch.where(self.on, self.rest + 1, 0)
        self.ref = torch.where(self.touchdown, self.stance_z.flip(1), self.ref)
        self.stance_z = torch.where(self.on, self.sole[..., 2], self.stance_z)
        where = torch.cat([self.sole[..., :2], self.sole_yaw[..., None]], -1)
        self.logit = self.label(where, self.ref)

        c, s = torch.cos(data.heading_w), torch.sin(data.heading_w)
        x, y = data.root_link_lin_vel_w[:, :2].unbind(-1)
        now = torch.stack([c * x + s * y, c * y - s * x], -1)
        self.mean_vel = self.mean_vel + self.env.step_dt / STRIDE * (now - self.mean_vel)

        self._judge_step_length()
        if self.landings is not None:
            self.landings.touchdown(self.sole[..., :2], self.touchdown)
        self._judge_walk()

    def _judge_step_length(self) -> None:
        """Difference between this step's length and the other foot's last one."""
        ahead = torch.stack([torch.cos(self.heading), torch.sin(self.heading)], -1)
        between = ((self.sole[:, 0, :2] - self.sole[:, 1, :2]) * ahead).sum(-1)
        lead = torch.stack([between, -between], -1)
        gap = torch.where(self.touchdown, lead - self.lead.flip(1), 0.0).abs().amax(-1)
        straight = (self.command[:, 0] > 0.2) & (self.command[:, 1:].abs().amax(-1) < 0.2)
        even = straight & self.symmetric[self.tile_column[self.tile]]
        self.uneven = torch.where(even, 1 - torch.exp(-((gap / 0.08) ** 2)), 0.0)
        self.lead = torch.where(self.touchdown, lead, self.lead)

    def _judge_walk(self) -> None:
        data = self.robot.data
        pelvis = data.root_link_pos_w
        tilted = data.projected_gravity_b[:, 2] > -0.342  # 70 degrees
        high, climbs = (k[self.tile_column[self.tile]] for k in (self.high_steps, self.climbs))
        # Above the lower of the two last footholds, so that retracting the legs is no fall.
        # Who jumps off a ledge is far below them before landing: there the ground ahead counts.
        beneath = self.grid.sample(pelvis[:, :2])
        ahead = torch.minimum(beneath, self.grid.sample(self.sole[..., :2]).amin(1))
        base = self.stance_z.amin(1)
        base = torch.where(high, torch.minimum(base, ahead), base)
        # Who climbs leans over the edge, with the pelvis close to it.
        near = torch.where(climbs, 0.05, 0.12)
        low = (pelvis[:, 2] - base < 0.3) | (pelvis[:, 2] - beneath < near)
        sunk = (self.on & (self.sole[..., 2] < self.ref - 0.5)).any(1) & ~high
        self.fell = tilted | low | sunk | ~torch.isfinite(pelvis).all(-1)
        rated = torch.sigmoid(self.logit) < self.threshold()[:, None]
        self.bad_step = (self.touchdown & rated).any(1) & (not self.cfg.fixed)
        if self.cfg.precise:
            self._judge_miss(self.touchdown & rated)
        course = self.heading + self.way
        ahead = torch.stack([torch.cos(course), torch.sin(course)], -1)
        self.progress = ((pelvis[:, :2] - self.start) * ahead).sum(-1)
        self.frontier = torch.maximum(self.frontier, self.progress)
        self.rise = (pelvis[:, 2] - self.top).clamp(min=0)
        self.top = self.top + self.rise
        self.walked |= (self.progress > GOAL) & ~self.fell
        off = (pelvis[:, :2] - self.tile_centre[self.tile]).abs().amax(-1)
        self.left_tile = off > 3.75

    def _judge_miss(self, bad: torch.Tensor) -> None:
        """How far the bad steps (n, 2) are from the nearest spot that the label rates as good."""
        self.miss[:] = 0.0
        robot, foot = bad.nonzero(as_tuple=True)
        spots = self.reader.spots
        xy, yaw = self.sole[robot, foot, None, :2] + spots, self.sole_yaw[robot, foot, None, None]
        where = torch.cat([xy, yaw.expand(-1, len(spots), 1)], -1)
        good = self.label(where, self.ref[robot, foot, None].expand(-1, len(spots))) > 0
        far = torch.where(good, spots.norm(dim=-1) / 0.15, 1.0).clamp(max=1).amin(-1)
        self.miss.index_reduce_(0, robot, far, "amax")

    def scheduled(self, points: tuple[tuple[int, float], ...]) -> float:
        """Value of a schedule at the current training iteration."""
        return float(np.interp(self.env.common_step_counter / ROLLOUT, *zip(*points, strict=True)))

    def threshold(self) -> torch.Tensor:
        """Lowest rating of a touchdown with which each robot may walk on."""
        ahead = torch.full_like(self.way, self.scheduled(self.cfg.threshold))
        aside = self.scheduled(self.cfg.threshold_aside)
        column = self.tile_column[self.tile]
        aside = torch.where(self.ordinary[column], 0.0, aside)
        climb = self.scheduled(self.cfg.threshold_climb)
        limit = torch.where(self.kind_of_way > 0, aside, ahead)
        return torch.where(self.climbs[column], climb, limit)

    # --- Start of an episode ------------------------------------------------------------

    def reset(self, ids: torch.Tensor) -> None:
        n, dev = len(ids), self.env.device
        u = lambda low, high, *shape: low + (high - low) * torch.rand(n, *shape, device=dev)  # noqa: E731
        if not self.cfg.fixed:
            self._learn_from(ids)
            self.roam[ids] = (u(0, 1) < self.cfg.roam_share) & self.ordinary.any()
            kind, self.tile[ids] = self._draw(self.roam[ids])
            low, high = self.sectors[kind].unbind(-1)
            self.kind_of_way[ids] = kind
            self.way[ids] = u(low, high) * torch.where(u(0, 1) < 0.5, -1, 1)
        centre = self.tile_centre[self.tile[ids]]
        xy = centre + u(-0.15, 0.15, 2)
        yaw = u(-torch.pi, torch.pi)
        around = 0.15 * torch.tensor([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]], device=dev)
        ground = self.grid.sample(xy[:, None] + around).amax(1)
        zero = torch.zeros(n, device=dev)
        pose = torch.cat(
            [xy, (ground + STANDING + 0.01)[:, None], quat_from_euler_xyz(zero, zero, yaw)], -1
        )
        push = 0.0 if self.cfg.fixed else 0.3
        self.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
        self.robot.write_root_link_velocity_to_sim(u(-push, push, 6), env_ids=ids)
        bend = 0.02 if self.cfg.fixed else 0.1
        q = self.q0[ids] + u(-bend, bend, self.q0.shape[1])
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)

        self.start[ids] = xy
        self.stance_z[ids] = ground[:, None]
        self.ref[ids] = ground[:, None]
        self.air[ids], self.rest[ids], self.lead[ids] = 0, 0, 0.0
        self.walked[ids], self.frontier[ids] = False, 0.0
        # Standing tall or swaying is no climb: that starts 3 cm above the usual height.
        self.top[ids], self.rise[ids] = ground + STANDING + 0.03, 0.0

        self.mean_vel[ids] = 0.0
        self.heading[ids] = yaw if self.cfg.fixed else wrap_to_pi(yaw + u(-0.3, 0.3))
        aside = fastest(self.way[ids]) * u(0.6, 1.1)
        self.speed[ids] = torch.where(self.kind_of_way[ids] > 0, aside, u(*self.cfg.speed))
        begin = torch.where(u(0, 1) < self.cfg.pause_share, u(0.0, 4.0), 1e6)
        stands = (u(0, 1) < self.cfg.stand_share) & (not self.cfg.fixed)
        begin, last = torch.where(stands, 0.0, begin), torch.where(stands, u(3, 20), u(1, 4))
        self.stands[ids] = stands
        self.pause[ids] = torch.stack([begin, begin + last], -1)
        self.next_drift[ids] = 0.0
        self.imu_error[ids] = self.cfg.imu_error * torch.randn(n, 5, device=dev)

        self.scanner.reset(ids)
        if self.landings is not None:
            self.landings.close(ids)
        self.fresh[ids] = True
        self._resets += 1

    def _learn_from(self, ids: torch.Tensor) -> None:
        """Note how the walks of robots ``ids`` went on their kinds and levels."""
        done = self.env.episode_length_buf[ids] > 1
        log = self.env.extras.setdefault("log", {})
        if done.any():
            e = ids[done]
            strayed = self.left_tile & ~self.walked & ~self.fell
            for name, flag in (("fell", self.fell), ("bad_step", self.bad_step),
                               ("walked", self.walked), ("strayed", strayed)):  # fmt: skip
                log[f"Walk/end_{name}"] = flag[e].float().mean()
            e = e[~self.roam[e] & ~self.stands[e]]
            kinds, levels = self.success.shape[1:]
            cell = self.kind_of_way[e] * kinds + self.tile_column[self.tile[e]]
            cell = cell * levels + self.tile_row[self.tile[e]]
            ok = self.walked[e] & ~self.fell[e] & ~self.bad_step[e]
            size = self.success.numel()
            count = torch.bincount(cell, minlength=size)
            keep = (0.97 ** count.float()).view_as(self.success)

            def renew(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
                total = torch.bincount(cell, weights=new.float(), minlength=size)
                mean = (total / count.clamp(min=1)).view_as(old).float()
                return keep * old + (1 - keep) * mean

            self.success = renew(self.success, ok)
            self.seconds = renew(self.seconds, self.env.episode_length_buf[e] * self.env.step_dt)
        log["Walk/open_levels"] = self._open()[0].float().sum(1).mean()
        log["Walk/success_all"] = self.success[0].mean()
        easy = sum(level <= 5 for level in self.cfg.levels)
        for name, success in zip(WAYS, self.success, strict=True):
            log[f"Walk/to_level_5_{name}"] = success[:, :easy].mean()
        for name in terrain.EXTRA:
            if name.name in self.cfg.names:
                row = self.success[0, self.cfg.names.index(name.name)]
                for i, level in enumerate(self.cfg.levels):
                    log[f"Walk/{name.name}_{level}"] = row[i]
        log["Walk/threshold"] = torch.tensor(self.scheduled(self.cfg.threshold))
        log["Walk/threshold_aside"] = torch.tensor(self.scheduled(self.cfg.threshold_aside))
        # Speed (m/s) of robots that were told to stand more than a second ago.
        t = self.env.episode_length_buf * self.env.step_dt
        still = (t > self.pause[:, 0] + 1) & (t < self.pause[:, 1])
        log["Walk/creep"] = (self.mean_vel.norm(dim=-1) * still).sum() / still.sum().clamp(min=1)
        # Success on the easiest level says whether walking itself has been learned.
        log["Walk/success_first"] = self.success[0, :, 0].mean()

    def _open(self) -> torch.Tensor:
        """A level opens in a direction once enough walks succeed there on every easier one."""
        passed = torch.cumprod((self.success > OPENS).long(), -1).bool()
        first = torch.ones_like(passed[..., :1])
        return torch.cat([first, passed[..., :-1]], -1) & self.allowed

    def _shares(self) -> torch.Tensor:
        """Shares of the practice time of the directions in ``WAYS``."""
        aside = self.scheduled(self.cfg.aside)
        return torch.tensor([1 - aside, *(aside * s for s in SPLIT)], device=self.success.device)

    def _draw(self, roam: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Direction and tile of new walks: the more of them fail, the more time is spent there.

        Robots that ``roam`` get ordinary ground up to level 5, or any other on which walks
        succeed in every direction; about one in four gets a flat floor.
        """
        n, open_ = len(roam), self._open()
        need = torch.where(open_, 0.2 + 1 - self.success, 0.0)
        for name, times in self.cfg.focus:
            need[:, self.cfg.names.index(name)] *= times
        time = need / need.sum((1, 2), keepdim=True) * self._shares()[:, None, None]
        weight = time / self.seconds.clamp(min=0.5)
        cell = torch.multinomial(weight.view(-1), n, replacement=True)
        kinds, levels = self.success.shape[1:]
        way, cell = cell // (kinds * levels), cell % (kinds * levels)
        if roam.any():
            easy = torch.tensor(self.cfg.levels, device=cell.device) <= 5
            easy[0] = True
            often = torch.tensor([5.0 if k == "flat" else 1.0 for k in self.cfg.names])
            fair = self.ordinary[:, None] | (self.success > FAIR).all(0)
            weight = open_[0] * easy * fair * often.to(cell.device)[:, None]
            cell = torch.where(roam, torch.multinomial(weight.view(-1), n, True), cell)
            way = torch.where(roam, 0, way)
        column, level = cell // levels, cell % levels
        seed = torch.randint(len(self.cfg.seeds), (n,), device=cell.device)
        return way, (seed * levels + level) * kinds + column

    # --- Before the observations ----------------------------------------------------------

    def observe(self) -> None:
        """Commands, proprioception, map and lookups for the next action."""
        key = (self.env.common_step_counter, self._resets)
        if key == self._seen:
            return
        self._seen = key
        self._update_command()
        self._update_proprio()
        self._update_map()
        self._read_map()
        self.fresh[:] = False

    def _update_command(self) -> None:
        n, dev = self.env.num_envs, self.env.device
        t = self.env.episode_length_buf * self.env.step_dt
        yaw = self.robot.data.heading_w
        new = self.roam & (t >= self.next_drift)
        if new.any():
            u = torch.rand(n, 7, device=dev)
            low = torch.tensor([-0.5, -0.4, -1.0], device=dev)
            high = torch.tensor([1.0, 0.4, 1.0], device=dev)
            # Each stick is at rest half of the time, and one time in eight all of them are.
            drift = (low + (high - low) * u[:, :3]) * (u[:, 3:6] > 0.5)
            # The left stick moves in a circle.
            full = torch.stack([torch.where(drift[:, 0] > 0, AHEAD, BACK),
                                torch.full((n,), SIDE, device=dev)], -1)  # fmt: skip
            drift[:, :2] /= (drift[:, :2] / full).norm(dim=-1, keepdim=True).clamp(min=1)
            self.drift = torch.where(new[:, None], drift, self.drift)
            self.next_drift = torch.where(new, t + 3 + 3 * u[:, 6], self.next_drift)
        stand = (t >= self.pause[:, 0]) & (t < self.pause[:, 1])
        stand |= self.roam & (self.drift == 0).all(-1)
        # Like an operator's stick, a turning command moves the heading that is to be kept.
        turned = torch.where(new | (self.roam & stand), yaw, self.heading)
        turned = wrap_to_pi(turned + self.drift[:, 2] * self.env.step_dt)
        self.heading = torch.where(self.roam, turned, self.heading)
        turn = wrap_to_pi(self.heading - yaw).clamp(-1, 1)
        speed = self.speed[:, None] * torch.stack([torch.cos(self.way), torch.sin(self.way)], -1)
        speed = torch.where(self.roam[:, None], self.drift[:, :2], speed)
        command = torch.cat([speed, turn[:, None]], -1)
        self.command = torch.where(stand[:, None], 0.0, command)

    def _update_proprio(self) -> None:
        data = self.robot.data
        frame = proprio_frame(
            data.root_link_ang_vel_b, data.projected_gravity_b, data.joint_pos_biased - self.q0,
            data.joint_vel, self.env.action_manager.action,
        )  # fmt: skip
        if self.cfg.noise:
            frame = with_errors(frame, self.imu_error)
        rolled = torch.cat([self.history[:, 1:], frame[:, None]], 1)
        self.history = torch.where(self.fresh[:, None, None], frame[:, None], rolled)
        self.proprio = self.history.flatten(1)

    def _pose(self) -> torch.Tensor:
        data = self.robot.data
        return torch.cat([data.root_link_pos_w[:, :2], data.heading_w[:, None]], -1)

    def _update_map(self) -> None:
        """A scan every 0.1 s, ready 20 to 80 ms later and used until the next is."""
        now = self.env.common_step_counter
        pose, z_ref = self._pose(), self.robot.data.root_link_pos_w[:, 2] - STANDING
        scan = ((now + self.phase) % SCAN_EVERY == 0) | self.fresh
        self.pending = torch.where(scan[:, None], pose, self.pending)
        self.pending_z = torch.where(scan, z_ref, self.pending_z)
        self.scan_step = torch.where(scan, now, self.scan_step)
        self.scanner.capture(scan)
        delay = torch.randint_like(self.due, 1, self.cfg.slowest_map + 1)
        self.due = torch.where(self.fresh, 0, torch.where(scan, delay, self.due - 1))
        ids = (self.due == 0).nonzero()[:, 0]
        if len(ids):
            at = self.pending[ids]
            self.maps.store(ids, *self.scanner.scan(ids, at, self.pending_z[ids]), at)
            self.map_step[ids] = self.scan_step[ids]

    def _read_map(self) -> None:
        maps, reader = self.maps, self.reader
        age = (self.env.common_step_counter - self.map_step)[:, None] * self.env.step_dt
        x, lookups, coarse = reader.look(self.proprio, self.command, age, maps.values)
        self.lookups = lookups.detach()
        if self.landings is not None and self.env.common_step_counter % 4 == 0:
            self.landings.record(x, maps.pose)

        def collect(lookups: torch.Tensor) -> torch.Tensor:
            hold = maps.hold(reader.feet(lookups)) if maps.from_heights else None
            return reader.collect(self.command, age, maps.values, lookups, coarse, hold).detach()

        self.reading = collect(self.lookups)
        if self.expert_query is not None:
            climbs = self.climbs[self.tile_column[self.tile]].float()[:, None]
            self.expert_reading = torch.cat([climbs, collect(self.expert_query(x))], -1)

    # --- Query head --------------------------------------------------------------------------

    def train_query(self, steps: int = 4, batch: int = 4096) -> float:
        """Fit the query head to landings recorded at least a second ago."""
        total = 0.0
        for _ in range(steps):
            data = self.landings.sample(batch, min_age=12)
            if data is None:
                return 0.0
            x, landed, known = (d.clone() for d in data)
            if self.mirror is not None:
                twin = self.mirror("lookups", landed.flatten(1)).view_as(landed)
                x, landed = torch.cat([x, self.mirror("query", x)]), torch.cat([landed, twin])
                known = torch.cat([known, known[:, [1, 0, 3, 2]]])
            loss = self.query.loss(x, landed, known)
            self.query_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.query_opt.step()
            total += float(loss.detach())
        return total / steps

    def landing_error(self) -> torch.Tensor | None:
        """Median distance between predicted and actual next touchdown of each foot."""
        data = self.landings.sample(4096, min_age=12)
        if data is None:
            return None
        x, landed, known = data
        with torch.no_grad():
            return (self.query(x) - landed).norm(dim=-1)[:, :2][known[:, :2]].median()

    def forget(self) -> None:
        """Start the curriculum anew."""
        self.success = torch.zeros_like(self.success)
        self.seconds = torch.full_like(self.success, 2.0)

    def state_dict(self) -> dict:
        return {"query": self.query.state_dict(), "query_opt": self.query_opt.state_dict(),
                "names": self.cfg.names, **{k: getattr(self, k) for k in RECORD}}  # fmt: skip

    def load_state_dict(self, state: dict) -> None:
        self.query.load_state_dict(state["query"])
        self.query_opt.load_state_dict(state["query_opt"])
        # Kinds that the earlier training did not have start from their first level.
        old_names, names = tuple(state["names"]), tuple(self.cfg.names)
        if set(old_names) <= set(names):
            place = [names.index(k) for k in old_names]
            for k in set(RECORD) & set(state):
                # Before iteration 14,200 there was one table, for walking ahead.
                old = state[k] if state[k].dim() == 3 else state[k][None]
                levels = min(old.shape[2], len(self.cfg.levels))
                table = getattr(self, k)
                table[: len(old), place, :levels] = old[..., :levels].to(table.device)

    # --- For the critic -------------------------------------------------------------------------

    def privileged(self) -> torch.Tensor:
        """True state, without noise or delay."""
        data = self.robot.data
        n, pose = self.env.num_envs, self._pose()
        z = data.root_link_pos_w[:, 2:]
        ground = self.stance_z.amax(1, keepdim=True)
        scan = self.grid.sample(to_world(self.reader.coarse.expand(n, -1, -1), pose)) - ground
        feet = to_frame(self.sole[..., :2], pose)
        height = self.sole[..., 2] - ground
        c, s = torch.cos(pose[:, 2:]), torch.sin(pose[:, 2:])
        ahead = lambda v: torch.stack(  # noqa: E731
            [c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0], v[..., 2]], -1
        )
        around = self.reader.spots[self.reader.inner]
        near = self.grid.sample(to_world((feet[:, :, None] + around).flatten(1, 2), pose))
        return torch.cat(
            [
                self.command,
                ahead(data.root_link_lin_vel_w[:, None])[:, 0],
                0.25 * data.root_link_ang_vel_b, data.projected_gravity_b,
                data.joint_pos - self.q0, 0.05 * data.joint_vel,
                0.25 * self.env.action_manager.action,
                z - ground, feet.flatten(1), height, ahead(self.sole_vel).flatten(1), self.clearance,
                self.on.float(), 0.1 * self.air, 0.1 * self.logit.clamp(-10, 10),
                self.load / 400, self.lead,
                (near - ground).clamp(-1, 1), scan.clamp(-1, 1),
                self.lookups.flatten(1),
            ], -1,
        )  # fmt: skip
