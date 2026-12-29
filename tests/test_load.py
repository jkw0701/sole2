"""Checkpoints of the model-based trainer walk in the evaluations as they did in training."""

import torch
from mjlab.rl import RslRlVecEnvWrapper

from sole2.deploy import DeployPolicy
from sole2.encoder import Encoder
from sole2.firstorder import TrainCfg, Trainer, terrain_env_cfg
from sole2.load import load_policy, reads_freely
from sole2.task import WalkEnv


def test_a_saved_policy_acts_as_the_trained_one(tmp_path):
    torch.manual_seed(0)
    Encoder().save(tmp_path / "encoder.pt")
    small = (64, 64, 64)
    cfg = TrainCfg(encoder=str(tmp_path / "encoder.pt"), robots=16, remembered=20, model=small,
                   actor=small, critic=small)  # fmt: skip
    env_cfg = terrain_env_cfg(16, cfg.encoder)
    env_cfg.walk.names, env_cfg.walk.levels, env_cfg.walk.seeds = ("flat", "stones"), (1,), (0,)
    trainer = Trainer(WalkEnv(env_cfg, "cuda:0"), cfg, compile=False)
    trainer.collect(3)
    with torch.no_grad():
        trainer.actor.net[-1].weight.normal_()
        trainer.walk.observe()
        seen = torch.cat([trainer.walk.proprio, trainer.walk.reading], -1)
        wanted = trainer.actor(seen)
    path = str(tmp_path / "model.pt")
    trainer.save(path)
    assert reads_freely(path)
    # The network for the robot, from the map itself instead of from what was read there. Before
    # the wrapper below, which resets the robots.
    walk, saved = trainer.walk, torch.load(path, map_location="cpu", weights_only=False)
    age = (trainer.env.common_step_counter - walk.map_step)[:, None] * trainer.env.step_dt
    with torch.no_grad():
        action, lookups = DeployPolicy(saved).cuda()(
            walk.proprio, walk.command, age, walk.maps.values
        )
    assert torch.allclose(action, wanted, atol=1e-4)
    assert torch.allclose(lookups, walk.lookups[:, :4], atol=1e-5)
    query = trainer.reader.query.net[0].weight
    kept = query.detach().clone()
    with torch.no_grad():
        query.zero_()
        obs = {"proprio": trainer.walk.proprio, "reading": trainer.walk.reading}
        got = load_policy(path, RslRlVecEnvWrapper(trainer.env))
        assert torch.equal(query, kept)
        assert torch.allclose(got(obs), wanted, atol=1e-5)
    trainer.env.close()
