"""The walking environment: contacts, footholds, frames of the simulated sensors."""

from types import SimpleNamespace

import pytest
import torch

from sole2.encoder import Encoder
from sole2.maps import to_world
from sole2.policy import COARSE, PROPRIO, READING
from sole2.sensors import RAYS, Poses
from sole2.sticks import fastest
from sole2.task import (
    WalkEnv,
    climb,
    fall,
    fast_joints,
    make_env_cfg,
    progress,
    stalling,
    wrong_speed,
)
from sole2.walk import ROLLOUT, SECTORS, STANDING, Walk, WalkCfg

N = 32


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("encoder") / "encoder.pt"
    Encoder().save(path)
    walk = WalkCfg(names=("flat", "stairs_up"), levels=(5,), seeds=(0,), fixed=True, noise=False)
    walk.encoder = str(path)
    env = WalkEnv(make_env_cfg(N, walk), "cuda:0")
    env.reset()
    yield env
    env.close()


def _step(env, count, size=0.0):
    with torch.inference_mode():
        for _ in range(count):
            out = env.step(size * torch.randn(N, 29, device="cuda"))
    return out


def test_a_standing_robot_loads_its_feet_with_its_weight(env):
    env.reset()
    _step(env, 20)
    weight = env.sim.mj_model.body("robot/pelvis").subtreemass[0] * 9.81
    assert env.walk.on.float().mean() > 0.95
    assert float(env.walk.load.sum(1).mean()) == pytest.approx(float(weight), rel=0.1)
    # The start pad is level ground, so the label calls it safe.
    assert (env.walk.logit > 2).float().mean() > 0.95


def test_observations_are_complete_and_finite(env):
    obs = _step(env, 3, 0.3)[0]
    assert obs["proprio"].shape == (N, PROPRIO)
    assert obs["reading"].shape == (N, READING)
    assert READING == 4 + COARSE + 4 * 9 + 2 * 84
    assert all(torch.isfinite(x).all() for x in obs.values())


def test_the_newest_proprioception_comes_last(env):
    _step(env, 12, 0.3)
    w = env.walk
    gravity = env.scene["robot"].data.projected_gravity_b
    # Reset robots have only one frame, repeated; either way the last one is current.
    assert torch.allclose(w.proprio.view(N, 10, 93)[:, -1, 3:6], gravity, atol=1e-4)


def test_simulated_sensors_agree_with_the_terrain_around_walking_robots(env):
    _step(env, 11, 0.2)
    s, w = env.walk.scanner, env.walk
    ids = torch.arange(N, device="cuda")
    at = Poses(s.end, s.end, s.pelvis, s.yaw, s.cap_a, s.cap_b, s.r)
    _, cloud, flash = s.sensors.render(ids, at, points=True)
    p = torch.cat([cloud, flash], 1)
    pose = torch.cat([s.pelvis[:, :2], s.yaw[:, None]], -1)
    assert torch.allclose(pose, w.pending, atol=1e-5)
    zero = s.pelvis[:, 2] - STANDING
    error = p[..., 2] - (w.grid.sample(to_world(p[..., :2], pose)) - zero[:, None])
    seen = p.abs().sum(-1) > 0
    assert seen[:, :RAYS].sum() > 2000 * N and seen[:, RAYS:].sum() > 500 * N
    assert error[seen].abs().quantile(0.9) < 0.005


def test_landings_predicted_by_the_true_answer_have_no_error():
    from sole2.policy import QUERY, Landings

    book = Landings(4, 8, "cuda")
    pose = torch.zeros(4, 3, device="cuda")
    pose[:, 2] = torch.pi / 2
    book.record(torch.zeros(4, QUERY, device="cuda"), pose)
    feet = torch.tensor([[[0.0, 1.0], [0.5, 1.0]]], device="cuda").expand(4, -1, -1)
    landed = torch.tensor([[True, False]], device="cuda").expand(4, -1)
    book.touchdown(feet, landed)
    book.touchdown(feet + 1.0, landed)
    book.touchdown(feet + 2.0, landed)  # a third landing is not recorded
    # Facing along +y, a point one metre along +y lies straight ahead.
    assert torch.allclose(book.landed[0, 0, 0], torch.tensor([1.0, 0.0], device="cuda"), atol=1e-6)
    assert torch.allclose(book.landed[0, 0, 2], torch.tensor([2.0, -1.0], device="cuda"), atol=1e-6)
    assert book.count[0].tolist() == [[2, 0]] * 4


@torch.inference_mode()
def _carry(env, ahead, aside):
    """Put every robot ``ahead`` along and ``aside`` across its heading from its start."""
    w = env.walk
    env.reset()
    c, s = torch.cos(w.heading), torch.sin(w.heading)
    pose = env.scene["robot"].data.root_link_pose_w.clone()
    pose[:, 0] = w.start[:, 0] + c * ahead - s * aside
    pose[:, 1] = w.start[:, 1] + s * ahead + c * aside
    pose[:, 2] = w.grid.sample(pose[:, None, :2])[:, 0] + STANDING
    env.scene["robot"].write_root_link_pose_to_sim(pose)
    env.sim.forward()
    w._physics_step = -1
    w.after_physics()


def test_only_the_distance_along_the_heading_counts_as_success(env):
    w = env.walk
    _carry(env, 3.6, 0.0)
    assert w.walked.all()
    # 5.6 m to the side leaves the tile in every direction, but gets nowhere.
    _carry(env, 0.5, 5.6)
    assert w.left_tile.all() and not w.walked.any()


@torch.inference_mode()
def test_a_turning_command_moves_the_heading_that_is_kept(env):
    env.reset()
    w = env.walk
    try:
        w.roam[:], w.next_drift[:], w.pause[:] = True, 1e6, 1e6
        w.drift[:] = torch.tensor([0.3, 0.0, 0.5], device="cuda")
        before = w.heading.clone()
        _step(env, 10)
        turned = torch.remainder(w.heading - before + torch.pi, 2 * torch.pi) - torch.pi
        assert torch.allclose(turned, torch.full_like(turned, 0.1), atol=0.011)
        assert (w.command[:, 2] > 0).float().mean() > 0.9
        w.drift[:] = 0.0  # told to stand: no command at all
        _step(env, 1)
        assert (w.command == 0).all()
    finally:
        w.roam[:] = False
        env.reset()


@torch.inference_mode()
def test_only_joints_near_their_motors_top_speed_are_punished(env):
    robot = env.scene["robot"]
    knee = robot.joint_names.index("left_knee_joint")
    ankle = robot.joint_names.index("right_ankle_pitch_joint")
    assert env.motor_speed[knee] == 20 and env.motor_speed[ankle] == 30
    speed = torch.zeros(N, 29, device="cuda")
    speed[:, knee], speed[:, ankle] = 9.0, -14.0
    robot.write_joint_state_to_sim(robot.data.joint_pos.clone(), speed)
    assert (fast_joints(env) == 0).all()
    speed[:, ankle] = -30.0
    robot.write_joint_state_to_sim(robot.data.joint_pos.clone(), speed)
    assert torch.allclose(fast_joints(env), torch.tensor(0.25, device="cuda"))
    env.reset()


def test_ankles_and_waist_have_the_makers_torque_limit(env):
    model = env.sim.mj_model
    limit = {
        model.joint(model.actuator_trnid[k, 0]).name.split("/")[-1]: model.actuator_forcerange[k, 1]
        for k in range(model.nu)
    }
    for joint in ("left_ankle_pitch_joint", "right_ankle_roll_joint", "waist_pitch_joint"):
        assert limit[joint] == 35
    assert limit["left_knee_joint"] == 139 and limit["right_hip_pitch_joint"] == 88


def test_levels_open_in_turn_and_time_goes_where_walks_fail():
    ahead = [[0.9, 0.5, 0.05, 0.0, 0.0], [0.05, 0.8, 0.0, 0.0, 0.0]]
    back = [[0.9, 0.5, 0.4, 0.3, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]
    success = torch.tensor([ahead, back])
    seconds = torch.full((2, 2, 5), 2.0)
    seconds[0, 0, :2], seconds[1] = torch.tensor([8.0, 6.0]), 4.0
    cfg = SimpleNamespace(names=("a", "b"), levels=range(5), seeds=(0, 1), focus=())
    allowed = torch.tensor([[[True] * 5], [[True] * 3 + [False] * 2]])
    w = SimpleNamespace(success=success, seconds=seconds, cfg=cfg, allowed=allowed)
    w._open, w._shares = lambda: Walk._open(w), lambda: torch.tensor([0.7, 0.3])
    first, three = [True] + [False] * 4, [True] * 3 + [False] * 2
    assert w._open().tolist() == [[three, first], [three, first]]
    torch.manual_seed(0)
    nobody = torch.zeros(200_000, dtype=torch.bool)
    way, tile = Walk._draw(w, nobody)
    walks = torch.bincount(way * 10 + tile % 2 * 5 + tile // 2 % 5, minlength=20).view(2, 2, 5)
    time = walks * seconds
    want = (1.2 - success) * w._open()
    want = want / want.sum((1, 2), keepdim=True) * torch.tensor([0.7, 0.3])[:, None, None]
    assert torch.allclose(time / time.sum(), want, atol=0.01)
    assert tile.max() >= 10  # both seeds are used
    cfg.focus = (("b", 5.0),)
    way, tile = Walk._draw(w, nobody)
    spent = seconds[way, tile % 2, tile // 2 % 5]
    want[:, 1] *= 5
    want = want / want.sum((1, 2), keepdim=True) * torch.tensor([0.7, 0.3])[:, None, None]
    share = float((spent * (tile % 2 == 1)).sum() / spent.sum())
    assert share == pytest.approx(float(want[:, 1].sum()), abs=0.01)


def test_training_goes_on_with_a_kind_that_is_new():
    """The others keep their open levels, wherever they stand in the list; the new one has none."""
    net = SimpleNamespace(load_state_dict=lambda _: None)
    w = SimpleNamespace(cfg=SimpleNamespace(names=("a", "new", "b"), levels=range(3)),
                        query=net, query_opt=net, success=torch.zeros(5, 3, 3),
                        seconds=torch.full((5, 3, 3), 2.0))  # fmt: skip
    old = {"success": torch.rand(5, 2, 3), "seconds": torch.rand(5, 2, 3) + 3}
    Walk.load_state_dict(w, {"names": ("a", "b"), "query": {}, "query_opt": {}, **old})
    for k, new in (("success", 0.0), ("seconds", 2.0)):
        assert (getattr(w, k)[:, [0, 2]] == old[k]).all() and (getattr(w, k)[:, 1] == new).all()


def test_a_jump_off_a_ledge_is_no_fall_until_the_landing_fails():
    cases = [  # pelvis x and z, soles' x, last footholds, kind with high steps?, fallen?
        (0.5, 0.75, 0.5, (0.0, 0.0), True, False),  # stands on the ledge
        (1.1, 0.10, 1.2, (0.0, 0.0), True, False),  # flies, already below the ledge
        (1.1, 0.10, 1.2, (0.0, 0.0), False, True),  # the same over a pit
        (1.3, -0.10, 1.3, (0.0, -0.8), True, False),  # has landed with one foot
        (1.3, -0.55, 1.3, (-0.8, -0.8), True, True),  # has landed and collapsed
    ]
    n = len(cases)
    x, z, feet, footholds, high, fallen = zip(*cases, strict=True)
    w = Walk.__new__(Walk)
    w.env = SimpleNamespace(common_step_counter=0)
    never = ((0, 0.0),)
    w.cfg = SimpleNamespace(
        fixed=True, precise=0.0, threshold=never, threshold_aside=never, threshold_climb=never
    )
    w.grid = SimpleNamespace(sample=lambda xy: torch.where(xy[..., 0] < 1, 0.0, -0.8))
    pelvis = torch.stack([torch.tensor(x), torch.zeros(n), torch.tensor(z)], -1)
    level = torch.tensor([0.0, 0.0, -1.0]).expand(n, 3)
    w.robot = SimpleNamespace(
        data=SimpleNamespace(root_link_pos_w=pelvis, projected_gravity_b=level)
    )
    w.sole = torch.zeros(n, 2, 3)
    w.sole[..., 0] = torch.tensor(feet)[:, None]
    w.stance_z, w.ref = torch.tensor(footholds), torch.zeros(n, 2)
    w.on = w.touchdown = torch.zeros(n, 2, dtype=torch.bool)
    w.logit, w.heading, w.start = torch.zeros(n, 2), torch.zeros(n), torch.zeros(n, 2)
    w.way, w.kind_of_way = torch.zeros(n), torch.zeros(n, dtype=torch.long)
    w.walked, w.frontier = torch.zeros(n, dtype=torch.bool), torch.zeros(n)
    w.top, w.climbs = torch.zeros(n), torch.zeros(2, dtype=torch.bool)
    w.tile, w.tile_column = torch.tensor(high).long(), torch.arange(2)
    w.ordinary = torch.zeros(2, dtype=torch.bool)
    w.high_steps, w.tile_centre = torch.tensor([False, True]), torch.zeros(2, 2)
    w._judge_walk()
    assert w.fell.tolist() == list(fallen)
    # A pelvis 10 cm above the ground beneath it, both feet far below: a fall but for who climbs.
    pelvis[:] = torch.tensor([0.5, 0.0, 0.10])
    w.stance_z[:] = -0.5
    w._judge_walk()
    assert w.fell.all()
    w.climbs[:] = True
    w._judge_walk()
    assert not w.fell.any()


def test_a_climb_is_paid_for_once_and_failing_costs_less():
    column = torch.tensor([0, 1])
    w = SimpleNamespace(
        climbs=torch.tensor([False, True]), tile_column=column, tile=column,
        rise=torch.tensor([0.02, 0.02]), fell=torch.tensor([True, True]),
        mean_vel=torch.zeros(2, 2), command=torch.tensor([[0.7, 0.0, 0.0]] * 2),
    )  # fmt: skip
    env = SimpleNamespace(walk=w, step_dt=0.02)
    assert climb(env).tolist() == pytest.approx([0, 1]) and fall(env).tolist() == [1.0, 0.25]
    assert stalling(env).tolist() == [0, 1]
    w.mean_vel[:, 0] = 0.2
    assert stalling(env).tolist() == [0, 0]
    w.mean_vel[:, 0], w.command = 0.0, torch.zeros(2, 3)
    assert stalling(env).tolist() == [0, 0]  # told to stand


@torch.inference_mode()
def test_only_a_new_highest_point_counts_as_a_rise(env):
    env.reset()
    w, robot = env.walk, env.scene["robot"]
    pose, top = robot.data.root_link_pose_w.clone(), w.top.clone()
    risen = []
    for up in (0.05, 0.03, 0.05, 0.15):
        pose[:, 2] = top + up
        robot.write_root_link_pose_to_sim(pose)
        env.sim.forward()
        w._judge_walk()
        risen.append(float(w.rise.mean()))
    env.reset()
    assert risen == pytest.approx([0.05, 0.0, 0.0, 0.10], abs=1e-4)
    assert (w.rise == 0).all() and (w.top < top + 0.1).all()


@torch.inference_mode()
def test_a_poor_foothold_ends_walks_aside_only_over_pits_and_only_later(env):
    env.reset()
    w, now, ordinary = env.walk, env.common_step_counter, env.walk.ordinary
    w.after_physics()
    w.kind_of_way[:] = torch.arange(env.num_envs, device="cuda") % 5
    w.touchdown[:], w.logit[:] = True, torch.logit(torch.tensor(0.3))
    w.touchdown[:, 1] = False
    w.ordinary = torch.tensor([True, False], device="cuda")
    ahead, pits = w.kind_of_way == 0, ~w.ordinary[w.tile_column[w.tile]]
    try:
        w._judge_walk()
        assert not w.bad_step.any()  # in evaluations only falls count
        w.cfg.fixed = False
        for iteration, ends in ((16000, ahead), (22000, ahead | pits)):
            env.common_step_counter = iteration * ROLLOUT
            w._judge_walk()
            assert (w.bad_step == ends).all()
        w.touchdown[:] = False
        w._judge_walk()
        assert not w.bad_step.any()
    finally:
        env.common_step_counter, w.cfg.fixed, w.ordinary = now, True, ordinary
        env.reset()


def test_only_new_ground_pays_robots_that_walk_aside():
    t = lambda *v: torch.tensor(v)  # noqa: E731
    w = SimpleNamespace(
        command=t([-0.5, 0, 0]).expand(5, 3),
        mean_vel=t([-0.5, 0], [-0.5, 0], [-0.5, 0], [0.5, 0], [-0.5, 0]),
        kind_of_way=t(4, 4, 4, 4, 0),
        progress=t(1.0, 0.9, 0.5, 0.5, 0.5),
        frontier=torch.ones(5),
    )
    # At the farthest point, swaying near it, coming back to it, leaving it; and one that is
    # sent straight ahead may take a run-up.
    assert torch.allclose(progress(SimpleNamespace(walk=w)), t(1.0, 1.0, 0.0, -1.0, 1.0))


def test_speeds_are_judged_by_their_mean():
    """Haste costs robots on steady ground, any other error only those that are steered."""
    t = lambda *v: torch.tensor(v)  # noqa: E731
    w = SimpleNamespace(
        command=t(*[[0.5, 0, 0]] * 4, [0, 0.3, 0], [0, 0, 0], [0.5, 0, 0]),
        mean_vel=t([0.5, 0], [0.7, 0], [0.3, 0.1], [0.3, 0.1], [0.3, 0.3], [0.3, 0], [0.7, 0]),
        roam=t(True, False, False, True, True, False, False),
        way=torch.zeros(7),
        kind_of_way=torch.zeros(7),
        progress=torch.zeros(7),
        frontier=torch.zeros(7),
        tile=t(0, 0, 0, 0, 0, 0, 1),
        tile_column=t(0, 1),
        steady=t(True, False),
    )
    cost = wrong_speed(SimpleNamespace(walk=w))
    assert torch.allclose(cost[[0, 2, 6]], t(0.0, 0.0, 0.0), atol=1e-6)
    assert (cost[[1, 3, 4, 5]] > 0.8).all()
    assert torch.allclose(progress(SimpleNamespace(walk=w)), t(1.0, 1.0, 0.6, 0.6, 1.0, 0.0, 1.0))


def test_creeping_away_costs_a_robot_that_should_stand():
    """At 6 cm/s one that walks is right on target; one that stands is 70 cm off in 12 s."""
    t = lambda *v: torch.tensor(v)  # noqa: E731
    w = SimpleNamespace(
        command=t([0, 0, 0], [0, 0, 0], [0, 0, 0.5], [0.5, 0, 0]),
        mean_vel=t([0.01, 0], [-0.06, 0], [-0.06, 0], [0.44, 0]),
        roam=t(True, False, True, True),
        way=torch.zeros(4),
        tile=t(0, 0, 0, 0),
        tile_column=t(0),
        steady=t(True),
    )
    sways, creeps, turns, walks = wrong_speed(SimpleNamespace(walk=w)).tolist()
    assert sways < 0.05 and creeps > 0.7 and turns < 0.2 and walks < 0.2


def test_robots_that_are_steered_get_ordinary_ground(env):
    w = env.walk
    cfg, w.cfg = w.cfg, WalkCfg(names=("flat", "stairs_up"), levels=(5,), seeds=(0,))
    roam = torch.arange(3000, device="cuda") % 3 > 0
    ordinary, w.ordinary = w.ordinary, torch.tensor([False, True], device="cuda")
    way, tile = w._draw(roam)
    kind = w.tile_column[tile]
    # Where walks succeed in every direction, any ground is good enough for an operator.
    success, w.success = w.success, torch.full_like(w.success, 0.9)
    anywhere = w.tile_column[w._draw(roam)[1]]
    w.cfg, w.ordinary, w.success = cfg, ordinary, success
    assert (kind[roam] == 1).all() and (way[roam] == 0).all()
    assert 0.2 < kind[~roam].float().mean() < 0.8
    assert 0 < anywhere[roam].float().mean() < 1


def test_the_mean_velocity_follows_the_pelvis(env):
    w, robot = env.walk, env.scene["robot"]
    _step(env, 5, 0.3)
    w.mean_vel = before = torch.full((N, 2), 0.1, device="cuda")
    w._physics_step = -1  # judge the present state once more
    with torch.inference_mode():
        w.after_physics()
    yaw, v = robot.data.heading_w, robot.data.root_link_lin_vel_w[:, :2]
    ahead = torch.cos(yaw) * v[:, 0] + torch.sin(yaw) * v[:, 1]
    left = torch.cos(yaw) * v[:, 1] - torch.sin(yaw) * v[:, 0]
    want = before + 0.02 / 0.4 * (torch.stack([ahead, left], -1) - before)
    assert torch.allclose(w.mean_vel, want, atol=1e-5)


def test_a_wrong_direction_costs_robots_that_walk_aside():
    t = lambda *v: torch.tensor(v)  # noqa: E731
    w = SimpleNamespace(
        command=t([0.5, 0, 0], [0, 0.4, 0], [0, 0.4, 0]),
        mean_vel=t([0.4, 0.2], [0.2, 0.4], [0.2, 0.4]),
        roam=t(False, False, False),
        way=t(0.0, 1.57, 1.57),
        tile=t(0, 0, 1),
        tile_column=t(0, 1),
        steady=t(True, False),
    )
    ahead, aside, among_obstacles = wrong_speed(SimpleNamespace(walk=w)).tolist()
    assert ahead == 0 and aside > 0.8 and among_obstacles < 1e-6


@torch.inference_mode()
def test_robots_travel_where_their_way_points_and_look_where_they_did(env):
    w = env.walk
    env.reset()
    try:
        w.way[:], w.speed[:] = torch.pi / 2, 0.4
        w.start[:] = w.robot.data.root_link_pos_w[:, :2]
        yaw = w.robot.data.heading_w
        left = torch.stack([-torch.sin(yaw), torch.cos(yaw)], -1)
        w.start -= 1.5 * left  # as if it had walked there
        w._physics_step, w._seen = -1, None
        w.after_physics()
        w.observe()
        assert torch.allclose(w.progress, torch.full_like(w.progress, 1.5), atol=1e-3)
        want = torch.tensor([0.0, 0.4, 0.0], device="cuda").expand(N, 3)
        assert torch.allclose(w.command, want, atol=0.02)
    finally:
        w.way[:] = 0.0
        env.reset()


@torch.inference_mode()
def test_directions_are_drawn_as_asked_and_stay_within_the_sticks(env):
    w = env.walk
    cfg, count = w.cfg, env.common_step_counter
    w.cfg = WalkCfg(
        names=("flat", "stairs_up"), levels=(5,), seeds=(0,), aside=((0, 0.5), (1, 0.5))
    )
    w.sectors[:] = torch.deg2rad(torch.tensor(SECTORS, dtype=torch.float))
    try:
        seen = []
        for _ in range(60):
            w.reset(torch.arange(N, device="cuda"))
            seen.append(torch.stack([w.kind_of_way.float(), w.way, w.speed, w.roam.float()], -1))
        kind, way, speed, roam = torch.cat(seen).unbind(-1)
        assert torch.bincount(kind.long(), minlength=5).min() > 60
        low, high = w.sectors[kind.long()].unbind(-1)
        assert ((way.abs() >= low) & (way.abs() <= high)).all()
        assert (way > 0).any() and (way < 0).any()
        aside = kind > 0
        assert (speed[aside] <= 1.1 * fastest(way[aside]) + 1e-6).all()
        assert (kind[roam > 0] == 0).all()
    finally:
        w.cfg, env.common_step_counter = cfg, count
        w.way[:], w.kind_of_way[:], w.roam[:] = 0.0, 0, False
        env.reset()


def test_the_fastest_stick_in_each_direction():
    way = torch.deg2rad(torch.tensor([0.0, 90.0, 180.0, -90.0]))
    assert torch.allclose(fastest(way), torch.tensor([1.0, 0.4, 0.5, 0.4]), atol=1e-5)


def test_a_bad_step_costs_more_the_farther_it_is_from_a_good_spot():
    x, y = torch.meshgrid(torch.arange(-3, 4) * 0.05, torch.arange(-3, 4) * 0.05, indexing="ij")
    w = SimpleNamespace(
        miss=torch.ones(4),
        sole=torch.zeros(4, 2, 3),
        sole_yaw=torch.zeros(4, 2),
        ref=torch.zeros(4, 2),
        reader=SimpleNamespace(spots=torch.stack([x, y], -1).view(-1, 2)),
        label=lambda where, ref: 100 * (where[..., 0] - 0.04),  # good from x = 4 cm on
    )
    w.sole[:, :, 0] = torch.tensor([[0.0, 1.0], [-0.05, 0.0], [-1.0, 1.0], [0.0, 0.0]])
    bad = torch.tensor([[True, False], [True, True], [True, False], [False, False]])
    Walk._judge_miss(w, bad)
    # 5 cm off; 10 cm off with the worse foot; nothing good in reach; no bad step.
    assert w.miss.tolist() == pytest.approx([1 / 3, 2 / 3, 1.0, 0.0], abs=1e-5)
