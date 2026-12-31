"""One training iteration on the GPU, with settings of the first and the last one."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from sole2.policy import COARSE
from sole2.ppo import HOLD_STANDING
from sole2.task import WalkEnv, make_env_cfg, make_runner_cfg
from sole2.walk import ROLLOUT, WalkCfg


@pytest.fixture(scope="module")
def runner():
    walk = WalkCfg(names=("flat", "stairs_up"), levels=(1, 2), seeds=(0,), landing_robots=16)
    env = RslRlVecEnvWrapper(WalkEnv(make_env_cfg(64, walk), "cuda:0"))
    yield MjlabOnPolicyRunner(env, asdict(make_runner_cfg(1, "test")), None, "cuda:0")
    env.close()


@pytest.mark.parametrize("iteration, step", [(0, 0.01), (26000, 0.002)])
def test_the_policy_learns_with_the_scheduled_step_size(runner, iteration, step):
    runner.env.unwrapped.common_step_counter = iteration * ROLLOUT
    actor = runner.alg.actor
    before = [p.clone() for p in actor.parameters()]
    runner.learn(1)
    assert runner.alg.desired_kl == pytest.approx(step, rel=0.01)
    assert any((p != q).any() for p, q in zip(actor.parameters(), before, strict=True))
    assert all(torch.isfinite(p).all() for p in actor.parameters())


def test_only_the_walk_ahead_is_held_by_the_first_policy(runner):
    """The loss is the distance from the first policy, over robots that go ahead or stand."""
    alg = runner.alg
    obs = runner.env.get_observations().clone()
    size = obs.batch_size[0]
    ways = [[0.7, 0.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.4, 0.0], [-0.5, 0.0, 0.0]]
    obs["reading"][:, :3] = torch.tensor(ways, device="cuda").repeat(size // 4, 1)
    obs["reading"][:, 4 : 4 + COARSE] = 0.0
    alg.hold()
    first = alg.symmetry.first
    try:
        batch = SimpleNamespace(observations=torch.cat([obs, obs]))
        alg.actor(batch.observations, stochastic_output=True)
        assert float(alg.symmetry.compute_loss(alg.actor, batch, size)) < 1e-6
        std = first.distribution.std_param
        shift = torch.zeros(4, len(std), device="cuda")
        shift[0, 0], shift[1, 1], shift[2, 1], shift[3, 2] = 2 * std[0], std[1], 50.0, 50.0
        mean = alg.actor.output_mean.detach() + shift.repeat(size // 2, 1)
        moved = SimpleNamespace(output_mean=mean.requires_grad_())
        loss = alg.symmetry.compute_loss(moved, batch, size)
        # Half of the robots count. Those ahead are off by two standard deviations, the others by one.
        wanted = (0.5 * 2**2 + HOLD_STANDING * 0.5) / 2
        assert float(loss.detach()) == pytest.approx(wanted, rel=1e-4)
        loss.backward()
        assert float((mean.grad.abs().sum(-1) > 0).float().mean()) == pytest.approx(0.5)
        assert all(p.grad is None or not p.requires_grad for p in first.parameters())
        # In front of a high step only those that stand are held.
        batch.observations["reading"][:, 4] = 0.5
        mean.grad = None
        alg.symmetry.compute_loss(moved, batch, size).backward()
        held = mean.grad.abs().sum(-1).view(-1, 4) > 0
        assert held[:, 1].all() and not held[:, [0, 2, 3]].any()
    finally:
        alg.symmetry.first = None
