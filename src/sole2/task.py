"""The walking task on mjlab: rewards, terminations, randomization and settings.

Built on mjlab's managers and its G1. The ground is sole2's height grid with
sole2's contacts; mjlab's own terrain is a plane that collides with nothing.
Weights that the paper does not give (it names the penalties only) are chosen here,
starting from mjlab's velocity task.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg as Event
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg as Done
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import self_collision_cost
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.utils.lab_api.string import resolve_matching_names_values

from sole2 import terrain
from sole2.contact import TerrainContacts
from sole2.heightgrid import HeightGrid
from sole2.robot import ACTION_SCALE, MOTOR_SPEED, robot_cfg
from sole2.walk import Walk, WalkCfg

FEET = tuple(f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8))
FOOT_GEOM = "foot4_collision"
"""The foot geom whose friction the terrain contacts use."""
PUSH = 115.0
"""Largest push along each axis (N), 200 N in all."""
POSE_TOLERANCE = {
    ".*_hip_pitch_joint": 0.5, ".*_hip_roll_joint": 0.2, ".*_hip_yaw_joint": 0.2,
    ".*_knee_joint": 0.6, ".*_ankle_pitch_joint": 0.35, ".*_ankle_roll_joint": 0.15,
    "waist_yaw_joint": 0.2, "waist_roll_joint": 0.1, "waist_pitch_joint": 0.15,
    ".*_shoulder_pitch_joint": 0.3, ".*_shoulder_roll_joint": 0.2,
    ".*_shoulder_yaw_joint": 0.15, ".*_elbow_joint": 0.3, ".*_wrist_.*": 0.3,
}  # fmt: skip
"""Radians, close to mjlab's running gait: climbing bends hips and knees as much."""


@dataclass(kw_only=True)
class WalkEnvCfg(ManagerBasedRlEnvCfg):
    walk: WalkCfg = field(default_factory=WalkCfg)


class WalkEnv(ManagerBasedRlEnv):
    cfg: WalkEnvCfg
    walk: Walk

    def __init__(self, cfg: WalkEnvCfg, device: str = "cuda:0", **kwargs) -> None:
        self.tiles = terrain.load(cfg.walk.names, cfg.walk.levels, cfg.walk.seeds)
        self.grid = HeightGrid.from_tiles(self.tiles, device)
        super().__init__(cfg, device, **kwargs)

    def load_managers(self) -> None:
        model = self.sim.mj_model
        feet = {
            model.body(f"robot/{side}_ankle_roll_link").id: model.geom(
                f"robot/{side}_{FOOT_GEOM}"
            ).id
            for side in ("left", "right")
        }
        names = [model.geom(g).name for g in range(model.ngeom)]
        body = [g for g, k in enumerate(names) if k.endswith("_collision") and "_foot" not in k]
        ground = next(
            g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
        )
        TerrainContacts(model, self.grid, ground, feet, body).attach(self.sim.wp_model)
        self.sim.create_graph()
        self.walk = Walk(self, self.cfg.walk, self.grid, self.tiles)
        joints = self.scene["robot"].joint_names
        ids, _, speeds = resolve_matching_names_values(MOTOR_SPEED, joints)
        assert len(ids) == len(joints)
        self.motor_speed = torch.tensor(speeds, device=self.device)
        super().load_managers()


# --- Actions ------------------------------------------------------------------------


@dataclass(kw_only=True)
class DelayedTargetsCfg(JointPositionActionCfg):
    lags: tuple[int, ...] = (0, 4, 8)
    """Delays in physics steps of 5 ms; each episode draws one."""

    def build(self, env) -> DelayedTargets:
        return DelayedTargets(self, env)


class DelayedTargets(JointPositionAction):
    """Joint targets that reach the motors a fixed time after the policy sent them."""

    def __init__(self, cfg: DelayedTargetsCfg, env) -> None:
        super().__init__(cfg, env)
        self.lags = torch.tensor(cfg.lags, device=self.device)
        self.lag = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        depth = max(cfg.lags) // env.cfg.decimation + 2
        self.sent = self._offset.unsqueeze(1).repeat(1, depth, 1)
        self.substep = 0

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self.sent = torch.cat([self._processed_actions[:, None], self.sent[:, :-1]], 1)
        self.substep = 0

    def apply_actions(self) -> None:
        steps = self._env.cfg.decimation
        back = (self.lag - self.substep + steps - 1).clamp(min=0) // steps
        target = self.sent[torch.arange(self.num_envs, device=self.device), back]
        bias = self._entity.data.encoder_bias[:, self._target_ids]
        self._entity.set_joint_position_target(target - bias, joint_ids=self._target_ids)
        self.substep += 1

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        n = self.num_envs if env_ids is None else len(env_ids)
        self.sent[ids] = self._offset[ids].unsqueeze(1)
        self.lag[ids] = self.lags[torch.randint(len(self.lags), (n,), device=self.device)]


# --- Observations, terminations, events ------------------------------------------------


def proprioception(env: WalkEnv) -> torch.Tensor:
    env.walk.observe()
    return env.walk.proprio


def map_reading(env: WalkEnv) -> torch.Tensor:
    env.walk.observe()
    return env.walk.reading


def expert_reading(env: WalkEnv) -> torch.Tensor:
    env.walk.observe()
    return env.walk.expert_reading


def privileged(env: WalkEnv) -> torch.Tensor:
    env.walk.observe()
    return torch.cat([env.walk.privileged(), _physics(env)], -1)


def _physics(env: WalkEnv) -> torch.Tensor:
    """Friction and actuator delay of each robot."""
    geom = env.scene["robot"].indexing.geom_ids[_friction_index(env)]
    friction = env.sim.model.geom_friction[:, geom, 0]
    lag = env.action_manager.get_term("joints").lag.float() / 8
    return torch.stack([friction.expand(env.num_envs), lag], -1)


def _friction_index(env: WalkEnv) -> int:
    return env.scene["robot"].geom_names.index(f"left_{FOOT_GEOM}")


def fell(env: WalkEnv) -> torch.Tensor:
    env.walk.after_physics()
    return env.walk.fell


def bad_step(env: WalkEnv) -> torch.Tensor:
    env.walk.after_physics()
    return env.walk.bad_step


def left_tile(env: WalkEnv) -> torch.Tensor:
    env.walk.after_physics()
    return env.walk.left_tile & ~env.walk.fell


def follow_schedule(env: WalkEnv, env_ids: torch.Tensor | None) -> None:
    """Change the pushes and two of the rewards as training proceeds."""
    w = env.walk
    push = w.scheduled(w.cfg.pushes) * PUSH
    env.event_manager.get_term_cfg("push").params["force_range"] = (-push, push)
    env.reward_manager.get_term_cfg("uneven_gait").weight = -0.3 * w.scheduled(w.cfg.symmetry)
    env.reward_manager.get_term_cfg("alive").weight = w.scheduled(w.cfg.alive)


def start_walk(env: WalkEnv, env_ids: torch.Tensor | None) -> None:
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    env.walk.reset(ids)


# --- Rewards (all are rates per second) ---------------------------------------------------


def _velocity(env: WalkEnv) -> torch.Tensor:
    """Pelvis velocity in its yaw frame."""
    data = env.scene["robot"].data
    v, yaw = data.root_link_lin_vel_w, data.heading_w
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[:, 0] + s * v[:, 1], c * v[:, 1] - s * v[:, 0], v[:, 2]], -1)


def track_velocity(env: WalkEnv) -> torch.Tensor:
    """1 at the commanded velocity. Standing earns little even if the command is slow."""
    c = env.walk.command[:, :2]
    error = (_velocity(env)[:, :2] - c).square().sum(-1)
    return torch.exp(-error / (0.0625 + 0.16 * c.square().sum(-1)))


def off_heading(env: WalkEnv) -> torch.Tensor:
    """0 on the commanded heading: a wide term to find it and a narrow one to keep it.

    The pelvis swings by about 1 rad/s at every step, which hides a slow drift from a reward
    on the turning rate; the heading itself does not. Robots told to stand must not turn.
    """
    w, data = env.walk, env.scene["robot"].data
    still = w.command.abs().sum(-1) == 0
    error = torch.where(
        still, data.root_link_ang_vel_w[:, 2], wrap_to_pi(w.heading - data.heading_w)
    ).square()
    return 1 - 0.5 * torch.exp(-error / 0.5) - 0.5 * torch.exp(-error / 0.05)


def progress(env: WalkEnv) -> torch.Tensor:
    """Speed along the command as a share of the commanded speed: the reason to walk on.

    What a robot earns by standing in front of an obstacle has to be far less than what it
    earns by walking, or no obstacle is worth the risk of a bad step. The speed is a mean over
    a step: measured at every moment, the sway of the pelvis would make it pay to walk 0.1 to
    0.15 m/s too fast.

    Robots that walk back or sideways earn nothing on ground that they had already covered:
    else it pays to go to and fro in front of a step.
    """
    w = env.walk
    c = w.command[:, :2]
    size = c.norm(dim=-1)
    along = ((w.mean_vel * c).sum(-1) / size.clamp(min=0.1).square()).clamp(-1, 1)
    again = (w.kind_of_way > 0) & (w.progress < w.frontier - 0.15)
    along = torch.where(again, along.clamp(max=0), along)
    return torch.where(size > 0.1, along, 0.0)


def wrong_speed(env: WalkEnv) -> torch.Tensor:
    """0 at the commanded mean velocity, for robots that stand or follow an operator's sticks.

    The others may be slower, sidestep or take a run-up where the ground asks for it: for them
    only haste on steady ground counts, or any error there if they do not walk straight ahead,
    which sends them off course. A robot that is told to stand pays from a few cm/s on.
    With a wrong attitude sensor it leans, and if that were free it would creep away for ever.
    """
    w = env.walk
    c = w.command[:, :2]
    size = c.norm(dim=-1)
    haste = (w.mean_vel * c).sum(-1) / size.clamp(min=0.1) - size
    steady = w.steady[w.tile_column[w.tile]]
    exact = w.roam | (size == 0) | (steady & (w.way != 0))
    error = torch.where(exact, (w.mean_vel - c).norm(dim=-1), haste.clamp(min=0) * steady)
    still = w.command.abs().sum(-1) == 0
    return 1 - torch.exp(-((error / torch.where(still, 0.05, 0.14)) ** 2))


def single_support(env: WalkEnv) -> torch.Tensor:
    """Moving on while standing on one foot; full after 0.4 s, which makes the steps long."""
    w = env.walk
    held = torch.where(w.on, w.rest, w.air).amin(-1) * env.step_dt
    return (w.on.sum(-1) == 1) * (held / 0.4).clamp(max=1.0) * progress(env).clamp(min=0)


def airborne(env: WalkEnv) -> torch.Tensor:
    """Both feet off the ground: hops land hard, and only standing feet correct the odometry."""
    return (~env.walk.on).all(-1).float()


def low_affordance(env: WalkEnv) -> torch.Tensor:
    """Standing feet on ground the label rates below 0.88, up to 1 per foot."""
    w = env.walk
    return (((2 - w.logit) / 8).clamp(0, 1) * w.on).sum(-1)


def leaning(env: WalkEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """0 while the pelvis and the torso are level, towards 1 with their squared lean."""
    q = env.scene["robot"].data.body_link_quat_w[:, asset_cfg.body_ids]
    w, x, y, z = q.unbind(-1)
    lean = (2 * (x * z - w * y)).square() + (2 * (y * z + w * x)).square()
    return 1 - torch.exp(-lean.mean(-1) / 0.2)


def vertical_velocity(env: WalkEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_link_lin_vel_w[:, 2].square().clamp(max=4)


def rocking(env: WalkEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_link_ang_vel_b[:, :2].square().sum(-1).clamp(max=50)


class off_pose:
    """0 at the default joint positions; each joint has its own tolerance (as in mjlab)."""

    def __init__(self, cfg: Reward, env: WalkEnv) -> None:
        names = env.scene["robot"].joint_names
        _, _, tolerance = resolve_matching_names_values(cfg.params["tolerance"], names)
        self.tolerance = torch.tensor(tolerance, device=env.device)

    def __call__(self, env: WalkEnv, tolerance: dict[str, float]) -> torch.Tensor:
        error = env.scene["robot"].data.joint_pos - env.walk.q0
        return 1 - torch.exp(-(error / self.tolerance).square().mean(-1))


def _climbs(env: WalkEnv) -> torch.Tensor:
    return env.walk.climbs[env.walk.tile_column[env.walk.tile]]


def fall(env: WalkEnv) -> torch.Tensor:
    """Cheaper where the robot is to try steps that it cannot climb yet."""
    return env.walk.fell * torch.where(_climbs(env), 0.25, 1.0)


def missed(env: WalkEnv) -> torch.Tensor:
    """How far a bad step was from a good spot: the closer, the cheaper."""
    return env.walk.miss


def climb(env: WalkEnv) -> torch.Tensor:
    """Speed (m/s) at which the pelvis rises beyond its highest point of this walk so far.

    Every centimetre is paid for once, so an attempt that fails half way still earns something
    and bobbing up and down earns nothing (the ratchet of APEX, arXiv 2602.11143).
    """
    return env.walk.rise / env.step_dt * _climbs(env)


def stalling(env: WalkEnv) -> torch.Tensor:
    """Told to go on, but not getting on: takes away what a robot earns by not falling."""
    w = env.walk
    going = (w.mean_vel * w.command[:, :2]).sum(-1) > 0.1 * w.command[:, :2].norm(dim=-1)
    return _climbs(env) * (w.command[:, 0] > 0.1) * ~going


def foot_slip(env: WalkEnv) -> torch.Tensor:
    w = env.walk
    return (w.sole_vel[..., :2].square().sum(-1).clamp(max=4) * w.on).sum(-1)


def low_swing(env: WalkEnv) -> torch.Tensor:
    """Swinging feet that pass less than 6 cm above the ground, by their speed."""
    w = env.walk
    short = ((0.06 - w.clearance) / 0.06).clamp(0, 1)
    return (short * w.sole_vel[..., :2].norm(dim=-1).clamp(max=3) * ~w.on).sum(-1)


def narrow_stance(env: WalkEnv) -> torch.Tensor:
    gap = (env.walk.sole[:, 0, :2] - env.walk.sole[:, 1, :2]).norm(dim=-1)
    return ((0.14 - gap) / 0.14).clamp(0, 1)


def low_pelvis(env: WalkEnv) -> torch.Tensor:
    w = env.walk
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - w.stance_z.amax(1)
    return ((0.62 - height) / 0.1).clamp(0, 1)


def stepping_in_place(env: WalkEnv) -> torch.Tensor:
    still = env.walk.command.abs().sum(-1) == 0
    return still * (~env.walk.on).float().sum(-1)


def uneven_gait(env: WalkEnv) -> torch.Tensor:
    return env.walk.uneven / env.step_dt


def fast_joints(env: WalkEnv) -> torch.Tensor:
    """Joints that turn at more than half of the speed that their motors reach.

    Otherwise the ankles strike their end stops at up to 40 rad/s on uneven ground.
    """
    share = env.scene["robot"].data.joint_vel.abs() / env.motor_speed
    return (share - 0.5).clamp(min=0).square().sum(-1)


def hard_landing(env: WalkEnv) -> torch.Tensor:
    """Vertical force beyond 1.5 times the body weight, in body weights."""
    return (env.walk.load / 330 - 1.5).clamp(0, 5).sum(-1)


# --- Settings -------------------------------------------------------------------------------


def _no_ground_collision(spec: mujoco.MjSpec) -> None:
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            geom.contype = geom.conaffinity = 0


def make_env_cfg(num_envs: int = 4096, walk: WalkCfg | None = None) -> WalkEnvCfg:
    robot = robot_cfg()
    terms = lambda f: ObservationGroupCfg(terms={f.__name__: ObservationTermCfg(func=f)})  # noqa: E731
    walk = walk or WalkCfg()
    return WalkEnvCfg(
        walk=walk,
        decimation=4,
        episode_length_s=20.0,
        scene=SceneCfg(
            num_envs=num_envs,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": robot},
            sensors=(
                ContactSensorCfg(
                    name="feet_ground_contact",
                    primary=ContactMatch(
                        mode="subtree",
                        pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
                        entity="robot",
                    ),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found", "force"),
                    reduce="netforce",
                    num_slots=1,
                ),
                ContactSensorCfg(
                    name="self_collision",
                    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                    fields=("found", "force"),
                    reduce="none",
                    num_slots=1,
                    history_length=4,
                ),
            ),
            spec_fn=_no_ground_collision,
        ),
        sim=SimulationCfg(
            nconmax=40, njmax=250,
            mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=20),
        ),  # fmt: skip
        actions={
            "joints": DelayedTargetsCfg(
                entity_name="robot", actuator_names=(".*",), scale=ACTION_SCALE
            )
        },
        observations={
            "proprio": terms(proprioception),
            "reading": terms(map_reading),
            "critic": terms(privileged),
            **({"expert": terms(expert_reading)} if walk.expert else {}),
        },
        terminations={
            "fell": Done(func=fell),
            "bad_step": Done(func=bad_step),
            "left_tile": Done(func=left_tile, time_out=True),
            "time_out": Done(func=base.time_out, time_out=True),
        },
        rewards={
            "track_velocity": Reward(func=track_velocity, weight=1.0),
            "progress": Reward(func=progress, weight=3.0),
            "wrong_speed": Reward(func=wrong_speed, weight=-1.0),
            "off_heading": Reward(func=off_heading, weight=-1.0),
            "single_support": Reward(func=single_support, weight=2.0),
            "airborne": Reward(func=airborne, weight=-2.0),
            "alive": Reward(func=base.is_alive, weight=0.5),
            "low_affordance": Reward(func=low_affordance, weight=-1.0),
            "leaning": Reward(
                func=leaning, weight=-1.0,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("pelvis", "torso_link"))},
            ),
            "off_pose": Reward(func=off_pose, weight=-1.0, params={"tolerance": POSE_TOLERANCE}),
            "fall": Reward(func=fall, weight=-200.0),
            "missed": Reward(func=missed, weight=-200.0 * walk.precise),
            "climb": Reward(func=climb, weight=10.0),
            "stalling": Reward(func=stalling, weight=-0.5),
            "vertical_velocity": Reward(func=vertical_velocity, weight=-0.2),
            "rocking": Reward(func=rocking, weight=-0.02),
            "action_rate": Reward(func=base.action_rate_l2, weight=-0.05),
            "joint_limits": Reward(func=base.joint_pos_limits, weight=-10.0),
            "fast_joints": Reward(func=fast_joints, weight=-20.0),
            "torques": Reward(func=base.joint_torques_l2, weight=-5e-6),
            "joint_acc": Reward(func=base.joint_acc_l2, weight=-1e-7),
            "foot_slip": Reward(func=foot_slip, weight=-0.5),
            "low_swing": Reward(func=low_swing, weight=-0.5),
            "narrow_stance": Reward(func=narrow_stance, weight=-2.0),
            "low_pelvis": Reward(func=low_pelvis, weight=-1.0),
            "stepping_in_place": Reward(func=stepping_in_place, weight=-0.5),
            "uneven_gait": Reward(func=uneven_gait, weight=-0.3),
            "hard_landing": Reward(func=hard_landing, weight=-0.2),
            "self_collision": Reward(
                func=self_collision_cost, weight=-0.5,
                params={"sensor_name": "self_collision", "force_threshold": 10.0},
            ),
        },
        events={
            "start": Event(func=start_walk, mode="reset"),
            "schedule": Event(func=follow_schedule, mode="step"),
            "friction": Event(
                func=dr.geom_friction, mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot", geom_names=FEET), "operation": "abs",
                        "ranges": (0.3, 1.2), "shared_random": True},
            ),
            "gains": Event(
                func=dr.pd_gains, mode="startup",
                params={"kp_range": (0.85, 1.15), "kd_range": (0.8, 1.2)},
            ),
            "torso_mass": Event(
                func=dr.body_mass, mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                        "operation": "add", "ranges": (-1.0, 3.0)},
            ),
            "torso_com": Event(
                func=dr.body_com_offset, mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                        "operation": "add",
                        "ranges": {0: (-0.05, 0.05), 1: (-0.025, 0.025), 2: (-0.05, 0.05)}},
            ),
            "encoder_bias": Event(
                func=dr.encoder_bias, mode="startup", params={"bias_range": (-0.025, 0.025)}
            ),
            "push": Event(
                func=base.apply_body_impulse, mode="step",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                        "force_range": (-PUSH, PUSH), "torque_range": (0.0, 0.0),
                        "duration_s": (0.05, 0.25), "cooldown_s": (3.0, 8.0)},
            ),
        },
    )  # fmt: skip


def make_runner_cfg(iterations: int, name: str) -> RslRlOnPolicyRunnerCfg:
    hidden = (1024, 512, 256)
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            class_name="sole2.policy:SoleActor", hidden_dims=hidden, obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                              "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(hidden_dims=hidden, obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            class_name="sole2.ppo:SolePPO", learning_rate=1e-3, num_learning_epochs=5,
            num_mini_batches=4,
        ),
        obs_groups={"actor": ("proprio", "reading"), "critic": ("critic",)},
        num_steps_per_env=24, max_iterations=iterations, save_interval=250,
        experiment_name="sole2", run_name=name, logger="tensorboard", upload_model=False,
    )  # fmt: skip
