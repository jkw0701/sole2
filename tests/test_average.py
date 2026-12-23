"""The mean of several checkpoints."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from average import average  # noqa: E402


def test_only_the_policy_is_averaged():
    def checkpoint(i: int) -> dict:
        actor = {"w": torch.full((2, 3), float(i)), "count": torch.tensor(i)}
        return {"actor_state_dict": actor, "critic_state_dict": {"w": torch.ones(2) * i}, "iter": i}

    parts = [checkpoint(i) for i in (1, 2, 6)]
    out = average(parts)
    assert (out["actor_state_dict"]["w"] == 3).all()
    assert out["actor_state_dict"]["w"].dtype == torch.float32
    assert out["actor_state_dict"]["count"] == 6  # whole numbers are counters
    assert (out["critic_state_dict"]["w"] == 6).all() and out["iter"] == 6
    assert (parts[-1]["actor_state_dict"]["w"] == 6).all()  # the originals stay as they are
