"""Walking on terrain in imagination: maps, lookups, footholds and falls as in the simulator."""

import pytest
import torch

from sole2 import maps
from sole2.encoder import Encoder
from sole2.firstorder import KNOWN, TrainCfg, Trainer, terrain_env_cfg
from sole2.gaze import ALL, READING, View
from sole2.imagine import fallen, misstep
from sole2.maps import to_world
from sole2.task import WalkEnv
from sole2.walk import SCAN_EVERY

N = 64


@pytest.fixture(scope="module")
def trainer(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("encoder") / "encoder.pt"
    Encoder().save(path)
    cfg = TrainCfg(
        encoder=str(path), robots=N, remembered=80, warmup=0, fit_batches=2, fit_size=64,
        dream_size=32, dream_steps=8, model=(64, 64, 64), actor=(64, 64, 64), critic=(64, 64, 64),
    )  # fmt: skip
    env_cfg = terrain_env_cfg(N, str(path))
    env_cfg.walk.names, env_cfg.walk.levels = ("stairs_up", "stones", "climb_down"), (1, 3)
    env_cfg.walk.seeds = (0,)
    trainer = Trainer(WalkEnv(env_cfg, "cuda:0"), cfg, compile=False)
    trainer.collect(65)
    yield trainer
    trainer.env.close()


def _view(trainer):
    """The present maps of all robots, as they would be stored."""
    w = trainer.walk
    with torch.no_grad():
        w.observe()
    now = trainer.env.common_step_counter
    level = torch.where(w.map_step == w.scan_step, w.pending_z, trainer.map_level)
    return View(
        View.prepare(w.scanner.wide), w.maps.pose, level, w.maps.pose, level, now - w.map_step,
        w.pending, w.pending_z, now - w.scan_step, w.due.clone(),
        SCAN_EVERY - (now + w.phase) % SCAN_EVERY,
    )  # fmt: skip


def test_an_imagined_robot_reads_what_the_simulated_one_does(trainer):
    view, w = _view(trainer), trainer.walk
    age = 0.02 * view.age[:, None]
    _, lookups, _ = w.reader.look(w.proprio, w.command, age, view)
    reading = w.reader.collect(w.command, age, view, lookups)
    assert reading.shape == (N, READING) and lookups.shape == (N, ALL, 2)
    assert READING == 252
    assert torch.allclose(lookups, w.lookups, atol=1e-2)
    # Maps are kept in half precision, and the three best spots may swap places.
    assert ((reading - w.reading).abs() < 0.02).float().mean() > 0.97


def test_the_map_stays_on_the_ground_when_the_robot_walks_on(trainer):
    view = _view(trainer)
    pose = view.frame + torch.tensor([0.3, -0.1, 0.4], device="cuda")
    ahead = View(**{**vars(view), "frame": pose, "zero": view.zero + 0.2})
    spots = 0.4 * torch.rand(N, 20, 2, device="cuda")
    before = view.read(maps.to_frame(to_world(spots, pose), view.frame))
    after = ahead.read(spots)
    assert torch.allclose(after[0], before[0] - 0.2, atol=1e-3)
    assert torch.allclose(after[2], before[2], atol=1e-3)
    assert not ahead.read(torch.full((N, 1, 2), 5.0, device="cuda"))[4].any()


def test_scans_come_and_get_ready_as_in_the_simulator(trainer):
    view, w, slowest = _view(trainer), trainer.walk, trainer.walk.cfg.slowest_map
    ages, simulated = [], []
    for t in range(1, 200):
        pose = torch.full((N, 3), float(t), device="cuda")
        view = view.after(pose, pose[:, 0], slowest, SCAN_EVERY)
        if t > 10:
            ages.append(view.age.clone())
            # The frame is where the robot was when that scan was taken.
            assert torch.equal(view.frame[:, 0], (t - view.age).float())
            assert torch.equal(view.zero, view.frame[:, 0])
    with torch.no_grad():
        for _ in range(60):
            trainer.collect(1)
            w.observe()
            simulated.append(trainer.env.common_step_counter - w.map_step)
    ages, simulated = torch.cat(ages), torch.cat(simulated)
    assert ages.min() == 1 and ages.max() == SCAN_EVERY + slowest - 1
    assert simulated.max() <= SCAN_EVERY + slowest - 1
    walked = simulated[simulated > 0].float().mean()
    assert abs(ages.float().mean() - walked) < 0.4


def test_footholds_are_rated_as_in_the_simulator(trainer):
    w, world = trainer.walk, trainer.world
    w._physics_step = -1
    w.after_physics()
    body = trainer.dynamics.observer(trainer.state())
    assert torch.allclose(world.rating(body, w.ref), w.logit, atol=2e-2)


def test_falls_and_bad_steps_end_the_imagined_walk_where_they_end_the_simulated_one(trainer):
    w = trainer.walk
    body, task = trainer.dynamics.observer(trainer.state()), trainer.task()
    w._physics_step = -1
    w.after_physics()
    likely = fallen(body, trainer.task())
    assert ((likely > 0.5) == w.fell).float().mean() > 0.98
    state = trainer.state()
    state[:, 2] -= 0.6
    assert (fallen(trainer.dynamics.observer(state), task) > 0.9).all()
    down = torch.tensor([[True, False]], device="cuda").expand(3, -1)
    logit = torch.tensor([[0.1, -9.0], [-1.0, 5.0], [5.0, 5.0]], device="cuda")
    ends = misstep(logit, down, torch.tensor(0.5, device="cuda"))
    assert ends[0] == 0 and ends[1] > 0.95 and ends[2] == 0


def test_the_return_reaches_the_free_lookups(trainer):
    moment, push = trainer.moments(32), trainer.pushes(32)
    evenness, threshold = torch.tensor(1.0).cuda(), torch.tensor(0.5).cuda()
    with torch.no_grad():  # the first policy hardly listens to anything
        trainer.actor.net[-1].weight.normal_(0, 0.1)
    total = 0.0
    for t in range(4):
        moment, reward, over, known = trainer.dream_step(moment, push[t], evenness, threshold)
        total = total + reward * (1 - over)
    assert known.shape == (32, KNOWN)
    last = trainer.reader.query.net[-1].weight
    slope = torch.autograd.grad(total.mean(), last)[0].view(ALL, 2, -1)
    assert torch.isfinite(slope).all()
    assert (slope.abs().amax((1, 2)) > 0).all()


def test_an_iteration_teaches_policy_and_lookups_and_can_be_resumed(trainer, tmp_path):
    query = trainer.reader.query
    before = query.net[0].weight.detach().clone()
    for _ in range(3):
        log = trainer.iterate()
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in log.values())
    assert "dream/landing" in log and not torch.equal(before, query.net[0].weight)
    trainer.save(tmp_path / "m.pt")
    kept = query.net[0].weight.detach().clone()
    trainer.iterate()
    trainer.load(tmp_path / "m.pt")
    assert torch.equal(kept, query.net[0].weight)


def test_hopping_costs_and_a_foot_on_the_ground_does_not(trainer):
    state, task = trainer.state(), trainer.task()
    still, logit = torch.zeros(N, 29, device="cuda"), torch.zeros(N, 2, device="cuda")

    def flight(up: float) -> torch.Tensor:
        raised = state.clone()
        lowest = trainer.dynamics.observer(state).clearance.amin(-1)
        raised[:, 2] += up - lowest
        body = trainer.dynamics.observer(raised)
        return trainer.world.score(body, task, logit, still[:, :3], still, still, still)["flight"]

    assert (flight(0.0) < 0.01).all() and (flight(0.08) > 0.9).all()


def test_standing_still_pays_little_at_every_commanded_speed(trainer):
    state = trainer.state()
    state[:, 36:42] = 0  # velocity and spin of the pelvis
    body, task = trainer.dynamics.observer(state), trainer.task()
    logit, still = torch.zeros(N, 2, device="cuda"), torch.zeros(N, 29, device="cuda")
    for speed in (0.45, 0.7, 1.0):
        command = torch.zeros(N, 3, device="cuda")
        command[:, 0] = speed
        terms = trainer.world.score(body, task, logit, command, still, still, still)
        assert (terms["velocity"] < 0.07).all() and (terms["turning"] < 0.07).all()
