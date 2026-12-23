"""Shared by the tests: random networks for the robot's code, and what a fresh clone can test."""

from pathlib import Path

import pytest
import torch

from sole2.deploy import export
from sole2.encoder import Encoder
from sole2.policy import PROPRIO, READING, QueryHead, SoleActor

LABELS = Path(__file__).parents[1] / "outputs/labels/label_model.pt"
NEED_LABELS = ("test_maps.py", "test_mirror.py", "test_ppo.py", "test_rig.py", "test_walk.py")
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}


def pytest_collection_modifyitems(items):
    if not LABELS.exists():
        skip = pytest.mark.skip(reason="needs the foothold scores of scripts/train_labels.py")
        for item in items:
            if item.path.name in NEED_LABELS:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    """Random networks, saved the way training saves them, and exported."""
    from tensordict import TensorDict

    torch.manual_seed(0)
    out = tmp_path_factory.mktemp("deploy")
    obs = TensorDict({"proprio": torch.zeros(1, PROPRIO), "reading": torch.zeros(1, READING)}, 1)
    actor = SoleActor(
        obs, {"actor": ("proprio", "reading")}, "actor", 29, hidden_dims=(1024, 512, 256),
        activation="elu", obs_normalization=True, distribution_cfg=dict(DIST),
    )  # fmt: skip
    actor.obs_normalizer._mean.uniform_(-0.2, 0.2)
    actor.obs_normalizer._std.uniform_(0.5, 1.5)
    path = out / "model.pt"
    torch.save(
        {"actor_state_dict": actor.state_dict(), "walk": {"query": QueryHead().state_dict()}}, path
    )
    Encoder().save(out / "encoder.pt")
    export(path, out / "encoder.pt", out / "robot")
    return out
