"""A policy from before iteration 14,200 does the same with the wider view as before."""

import sys
from pathlib import Path

import torch
from tensordict import TensorDict

from sole2.maps import NX, NY
from sole2.policy import COARSE, PROPRIO, QUERY, READING, Reader, SoleActor

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from widen import CRITIC_SCAN, old_points, widen, widened  # noqa: E402

LESS = COARSE - 187


def _actor(reading: int) -> SoleActor:
    obs = TensorDict({"proprio": torch.zeros(1, PROPRIO), "reading": torch.zeros(1, reading)}, 1)
    return SoleActor(
        obs, {"actor": ("proprio", "reading")}, "actor", 29, hidden_dims=(8,), activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )  # fmt: skip


def test_the_wider_view_changes_nothing_at_first():
    torch.manual_seed(0)
    old, reader = _actor(READING - LESS), Reader()
    old.obs_normalizer._mean.normal_()
    old.obs_normalizer._std.uniform_(0.5, 2.0)
    query = torch.nn.Linear(QUERY - LESS, 5)
    critic = torch.nn.Linear(371, 4)
    slot = lambda p: {"step": torch.tensor(1.0), "exp_avg": p.clone(), "exp_avg_sq": p.square()}  # noqa: E731
    saved = {
        "actor_state_dict": old.state_dict(),
        "critic_state_dict": {
            "mlp.0.weight": critic.weight.detach(),
            **{f"obs_normalizer.{k}": torch.randn(1, 371) for k in ("_mean", "_var", "_std")},
        },
        "optimizer_state_dict": {"state": {3: slot(old.compress[0].weight.detach())}},
        "walk": {
            "query": {"net.0.weight": query.weight.detach()},
            "query_opt": {"state": {0: slot(query.weight.detach())}},
        },
    }
    new = widened(saved)
    actor = _actor(READING)
    actor.load_state_dict(new["actor_state_dict"])

    maps = torch.randn(6, 4, NX, NY)
    proprio, command, age = torch.randn(6, PROPRIO), torch.randn(6, 3), torch.rand(6, 1)
    x, _, coarse = reader.look(proprio, command, age, maps)
    lookups = 0.3 * torch.randn(6, 4, 2)
    wide = reader.collect(command, age, maps, lookups, coarse)
    was = (torch.cdist(reader.coarse, old_points()).amin(1) < 1e-3).nonzero()[:, 0]
    assert len(was) == 187
    narrow = torch.cat([wide[:, :4], coarse[:, was], wide[:, 4 + COARSE :]], -1)
    before = old(TensorDict({"proprio": proprio, "reading": narrow}, 6))
    after = actor(TensorDict({"proprio": proprio, "reading": wide}, 6))
    assert torch.allclose(before, after, atol=1e-5)

    w = new["walk"]["query"]["net.0.weight"]
    head = torch.cat([x[:, : PROPRIO + 4], coarse[:, was]], -1)
    assert torch.allclose(x @ w.T, head @ query.weight.T, atol=1e-3)
    assert new["critic_state_dict"]["mlp.0.weight"].shape == (4, 371 + LESS)
    assert new["optimizer_state_dict"]["state"][3]["exp_avg"].shape == (512, READING)
    assert new["walk"]["query_opt"]["state"][0]["exp_avg_sq"].shape == (5, QUERY)


def test_new_points_borrow_the_scale_of_their_nearest_neighbour():
    old, new = old_points(), Reader().coarse
    x = torch.cat([torch.zeros(CRITIC_SCAN), old[:, 0], torch.ones(10)])
    wide = widen(x[None], CRITIC_SCAN, copy=True)[0]
    scan = wide[CRITIC_SCAN : CRITIC_SCAN + len(new)]
    assert torch.allclose(scan, new[:, 0].clamp(-0.4, 1.2), atol=1e-6)
    assert (wide[:CRITIC_SCAN] == 0).all() and (wide[-10:] == 1).all()
