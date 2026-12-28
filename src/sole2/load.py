"""Policies of both trainers, ready to walk in an environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from sole2.firstorder import Stepper, Walker
from sole2.task import make_runner_cfg


def _read(path: str) -> dict:
    return torch.load(path, map_location="cuda", weights_only=False)


def reads_freely(path: str) -> bool:
    """Whether the policy needs ``WalkCfg.free_lookups``, which has to be set before the start."""
    d = _read(path)
    return "actor_state_dict" not in d and d["cfg"].get("encoder") is not None


def load_policy(path: str, env: RslRlVecEnvWrapper) -> Callable:
    """The policy in a checkpoint of ``train.py`` (PPO) or ``train_model.py``, without noise."""
    d, walk = _read(path), env.unwrapped.walk
    if "actor_state_dict" in d:
        runner = MjlabOnPolicyRunner(env, asdict(make_runner_cfg(1, "load")), None, "cuda:0")
        runner.load(path)
        return runner.get_inference_policy("cuda:0")
    sees, hidden = d["cfg"].get("encoder") is not None, tuple(d["cfg"]["actor"])
    actor = (Stepper if sees else Walker)(hidden).cuda().eval()
    actor.load_state_dict(d["actor"])
    if not sees:
        return lambda obs: actor(torch.cat([obs["proprio"], walk.command], -1))
    if not walk.cfg.free_lookups:
        raise ValueError("this policy needs WalkCfg(free_lookups=True)")
    walk.reader.query.load_state_dict(d["walk"]["query"])
    return lambda obs: actor(torch.cat([obs["proprio"], obs["reading"]], -1))
