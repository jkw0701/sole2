"""The model-based trainer: what is imagined has to mean the same as what is simulated."""

import pytest
import torch

from sole2.firstorder import KNOWN, Limit, Memory, TrainCfg, Trainer, flat_env_cfg, td_lambda
from sole2.imagine import WEIGHTS
from sole2.policy import FRAME, HISTORY
from sole2.task import WalkEnv

N = 64


def _tensors(*values):
    return [torch.tensor(v, device="cuda") for v in values]


@pytest.fixture(scope="module")
def trainer():
    torch.manual_seed(0)
    cfg = TrainCfg(
        robots=N, remembered=60, warmup=0, fit_batches=2, fit_size=64, dream_size=32,
        dream_steps=8, model=(64, 64, 64), actor=(64, 64, 64), critic=(64, 64, 64),
    )  # fmt: skip
    trainer = Trainer(WalkEnv(flat_env_cfg(N), "cuda:0"), cfg, compile=False)
    trainer.collect(30)
    yield trainer
    trainer.env.close()


def test_the_robot_is_seen_as_the_simulator_has_it(trainer):
    body, w = trainer.dynamics.observer(trainer.state()), trainer.walk
    w._physics_step = -1
    w.after_physics()
    assert torch.allclose(body.sole, w.sole, atol=1e-4)
    assert torch.allclose(body.sole_vel, w.sole_vel, atol=1e-3)
    assert torch.allclose(body.clearance, w.clearance, atol=1e-4)
    assert torch.allclose(body.yaw, trainer.robot.data.heading_w, atol=1e-4)


def test_motors_get_the_simulators_targets_and_give_its_torque(trainer):
    """The delays, the errors of the joint encoders and the random gains are all in here."""
    env, robot = trainer.env, trainer.robot
    action = 0.3 * torch.randn(N, 29, device="cuda")
    lag = trainer.action_term.lag // 4
    sent = torch.cat([action[:, None], trainer.sent], 1)
    with torch.no_grad():
        _, _, ended, late, _ = env.step(action)
    trainer.sent = torch.where((ended | late)[:, None, None], 0.0, sent[:, :2])
    go = ~(ended | late)
    motors = trainer.dynamics.motors
    target = motors.target(sent, lag, trainer.machine)
    assert len(lag[go].unique()) == 3
    assert torch.allclose(target[go], robot.data.joint_pos_target[go], atol=1e-5)
    torque = motors.torque(target, robot.data.joint_pos, robot.data.joint_vel, trainer.machine)
    assert torch.allclose(torque[go], robot.data.qfrc_actuator[go], atol=1e-2)


def test_the_policy_feels_the_same_in_imagination(trainer):
    w, world = trainer.walk, trainer.world
    with torch.no_grad():
        w.observe()
    body = trainer.dynamics.observer(trainer.state())
    total = 0.0
    for _ in range(200):  # the noise has a mean of zero
        total = total + world.feel(body, trainer.sent[:, 0], w.imu_error, trainer.machine)
    assert (total / 200 - w.history[:, -1]).abs().max() < 0.1
    command = trainer.task().command(body.yaw)
    assert torch.allclose(command, w.command, atol=1e-4)


def test_remembered_histories_are_those_the_policy_had(trainer):
    trainer.collect(HISTORY)  # another test may have stepped the simulator without a record
    with torch.no_grad():
        trainer.walk.observe()
        history = trainer.walk.history.clone()
        trainer.collect(1)
    robots = torch.arange(N, device="cuda")
    slot = trainer.memory.slot(torch.zeros(N, dtype=torch.long, device="cuda"))
    assert torch.allclose(trainer.memory.frames(slot, robots), history)


def test_histories_and_stretches_stay_within_a_walk():
    memory = Memory(20)
    for t in range(33):
        over = torch.tensor([t == 25, False], device="cuda")
        memory.add(frame=torch.full((2, FRAME), float(t), device="cuda"), over=over)
    newest = memory.slot(torch.zeros(2, dtype=torch.long, device="cuda"))
    seen = memory.frames(newest, torch.arange(2, device="cuda"))[..., 0]
    assert seen[0].tolist() == [26.0] * 4 + [27.0, 28.0, 29.0, 30.0, 31.0, 32.0]
    assert seen[1].tolist() == [float(t) for t in range(33 - HISTORY, 33)]
    slots, robots = memory.windows(200, 6)
    times = memory.data["frame"][slots, robots, 0]
    assert ((times[1:] - times[:-1]) == 1).all()
    first = times[:, robots == 0]
    assert not ((first[0] <= 25) & (first[-1] > 25)).any()


def test_the_return_has_a_slope_in_every_layer_of_the_policy(trainer):
    moment, push = trainer.moments(16), trainer.pushes(16)
    total = 0.0
    for t in range(4):
        moment, reward, over, known = trainer.dream_step(moment, push[t], *_tensors(1.0, 1e-6))
        total = total + reward * (1 - over)
    assert known.shape == (16, KNOWN)
    slopes = torch.autograd.grad(total.mean(), list(trainer.actor.net.parameters()))
    assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in slopes)


def test_an_iteration_changes_model_policy_and_critic(trainer, tmp_path):
    nets = (trainer.dynamics, trainer.actor, trainer.critic)
    before = [n.net[0].weight.detach().clone() for n in nets]
    log = trainer.iterate()
    assert set(WEIGHTS) <= {k.removeprefix("sim/") for k in log}
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in log.values())
    for old, net in zip(before, nets, strict=True):
        assert not torch.equal(old, net.net[0].weight)
    trainer.save(tmp_path / "m.pt")
    kept = trainer.actor.net[0].weight.detach().clone()
    trainer.iterate()
    trainer.load(tmp_path / "m.pt")
    assert torch.equal(kept, trainer.actor.net[0].weight)


def test_td_lambda_ends_at_a_fall():
    reward, over = torch.ones(3, 1), torch.tensor([[0.0], [1.0], [0.0]])
    value = torch.full((4, 1), 10.0)
    returns = td_lambda(reward, over, value, 0.9, 1.0)
    assert returns[:, 0].tolist() == pytest.approx([1.9, 1.0, 10.0])


def test_no_single_walk_decides_where_the_policy_goes():
    action = torch.zeros(4, 29, requires_grad=True)
    slope = torch.zeros(4, 29)
    slope[0, 0], slope[1, 1], slope[2, 2] = 1000.0, -0.1, 0.4
    (Limit.apply(action, 0.5) * slope).sum(-1).mean().backward()
    assert torch.allclose(4 * action.grad.norm(dim=-1), torch.tensor([0.5, 0.1, 0.4, 0.0]))
    assert (action.grad * slope >= 0).all()
