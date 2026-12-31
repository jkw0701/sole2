"""A robot on a mirrored tile that does the mirrored things sees and earns the same."""

import pytest
import torch

from sole2 import terrain
from sole2.mirror import Mirror
from sole2.policy import PATCH, PROPRIO, QUERY, READING
from sole2.robot import ACTION_SCALE
from sole2.task import WalkEnv, make_env_cfg
from sole2.walk import WalkCfg


class Even(torch.nn.Module):
    """A query head without a preference for one side."""

    def __init__(self, query, mirror):
        super().__init__()
        self.query, self.mirror = query, mirror

    def forward(self, x):
        twin = self.mirror("lookups", self.query(self.mirror("query", x)).flatten(1))
        return 0.5 * (self.query(x) + twin.view(-1, 4, 2))


@pytest.fixture(scope="module")
def twins():
    """Two robots; the second one's tile is the first one's in the mirror."""
    load = terrain.load

    def mirrored(*args):
        tiles = load(*args)
        n = terrain.N
        tiles.heights[n:, 1:] = tiles.heights[:n, :0:-1]
        return tiles

    walk = WalkCfg(
        names=("stairs_up",), levels=(5,), seeds=(0, 1), fixed=True, noise=False, slowest_map=1
    )
    cfg = make_env_cfg(2, walk)
    cfg.events = {"start": cfg.events["start"]}
    cfg.actions["joints"].lags = (4,)
    terrain.load = mirrored
    env = WalkEnv(cfg, "cuda:0")
    terrain.load = load
    torch.manual_seed(0)
    env.reset()
    w = env.walk
    w.mirror = Mirror(env.scene["robot"].joint_names, w.reader, "cuda")
    w.reader.query = Even(w.query, w.mirror)
    yield env
    env.close()


def _be_twins(env, turn):
    """Robot 1 does what robot 0 does, in the mirror."""
    w, robot = env.walk, env.scene["robot"]
    ids = torch.tensor([1], device="cuda")
    pose = robot.data.root_link_pose_w[:1].clone()
    speed = robot.data.root_link_vel_w[:1].clone()
    pose[:, :2] += w.tile_centre[1] - w.tile_centre[0]
    pose[:, 1] = 2 * w.tile_centre[1, 1] - pose[:, 1]
    pose = pose * torch.tensor([1, 1, 1, 1, -1, 1, -1.0], device="cuda")
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    flip = torch.tensor([1, -1, 1, -1, 1, -1.0], device="cuda")
    robot.write_root_link_velocity_to_sim(speed * flip, env_ids=ids)
    q, dq = robot.data.joint_pos[:1], robot.data.joint_vel[:1]
    robot.write_joint_state_to_sim(w.mirror("action", q), w.mirror("action", dq), env_ids=ids)
    w.heading[0], w.heading[1] = turn, -turn
    w.start[1], w.speed[1] = pose[0, :2], w.speed[0]
    w.phase[1] = w.phase[0]
    w.fresh[:] = True


def test_mirroring_twice_changes_nothing_and_sizes_fit(twins):
    w = twins.walk
    obs = twins.observation_manager.compute()
    sizes = {k: v.shape[1] for k, v in obs.items()}
    sizes |= {"query": QUERY, "action": 29, "lookups": 8, "expert": 1 + READING}
    assert sizes["proprio"] == PROPRIO and sizes["reading"] == READING
    assert set(sizes) == set(w.mirror.blocks)
    for name, size in sizes.items():
        x = torch.randn(3, size, device="cuda")
        assert len(w.mirror.blocks[name][0]) == size, name
        assert torch.equal(w.mirror(name, w.mirror(name, x)), x), name
        assert not torch.equal(w.mirror(name, x), x)


def test_the_robot_is_symmetric(twins):
    w = twins.walk
    assert torch.allclose(w.mirror("action", w.q0), w.q0, atol=1e-6)
    assert all(v == ACTION_SCALE[k.replace("left", "right")] for k, v in ACTION_SCALE.items())


def _best_spots() -> torch.Tensor:
    """Where the coordinates of the three best spots of each foot are in the actor's reading."""
    start = READING - 2 * PATCH
    return torch.cat([start + foot * PATCH + 75 + torch.arange(6) for foot in range(2)])


@pytest.mark.parametrize("turn", [0.0, 0.7])
@torch.inference_mode()
def test_a_mirrored_robot_sees_and_earns_the_same(twins, turn):
    """Sometimes a foot of one robot lands a moment before the other's, hence the medians.

    With other seeds the largest gap is 0.013 to 0.024; a coordinate with the wrong sign makes
    one of 0.1 or more.
    """
    env, w = twins, twins.walk
    gaps, rewards = {}, []
    for seed in range(9):
        torch.manual_seed(seed)
        env.reset()
        for _ in range(5):
            env.step(torch.zeros(2, 29, device="cuda"))
        _be_twins(env, turn)
        action = torch.zeros(1, 29, device="cuda")
        for k in range(4):
            action = 0.8 * action + 0.3 * torch.randn_like(action)
            obs, *_ = env.step(torch.cat([action, w.mirror("action", action)]))
            if k == 0:  # history and commands of before the change are still in there
                w.fresh[:] = True
                continue
            for name, x in obs.items():
                gaps.setdefault((k, name), []).append((w.mirror(name, x[0]) - x[1]).abs())
            rates = env.reward_manager._step_reward
            rewards.append((rates[0] - rates[1]).abs())
    for (k, name), gap in gaps.items():
        gap = torch.stack(gap).median(0).values
        if name == "reading":
            # Of spots that are equally good, both robots take the same and not the mirrored one.
            gap[_best_spots()] = 0.0
        assert gap.max() < 0.04, (k, name, gap.topk(5))
    gap = torch.stack(rewards).median(0).values
    assert gap.max() < 0.01, env.reward_manager.active_terms[int(gap.argmax())]
