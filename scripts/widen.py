"""Give a policy the wider view of the ground that all policies have since iteration 14,200.

Usage: python scripts/widen.py CHECKPOINT OUT.pt [--look]
Until then a policy saw the ground from 0.4 m behind to 1.2 m ahead and 0.5 m to either side:
enough to walk ahead, but not for the next steps to the side or back. Now it is 0.8 m behind
and 0.7 m to the sides. The new inputs start with weights of zero, so the policy does exactly
what it did before. With ``--look`` its query head also learns to point there, from walks in
all directions; that is where further training starts.
"""

import argparse
import os
from dataclasses import asdict

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

from sole2.policy import COARSE, LOOKUPS, PROPRIO, QueryHead, Reader

CRITIC_SCAN = 174
"""Where the ground heights start in the critic's input (Walk.privileged)."""


def old_points() -> torch.Tensor:
    x, y = torch.arange(17) * 0.1 - 0.4, torch.arange(11) * 0.1 - 0.5
    return torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).view(-1, 2)


def widen(x: torch.Tensor, start: int, copy: bool) -> torch.Tensor:
    """Tensor (..., m) whose last axis has the old view from ``start`` on, with the new view there.

    New points get zeros or, with ``copy``, the value of the nearest old one.
    """
    old, new = old_points(), Reader().coarse
    head, view, tail = x.split([start, len(old), x.shape[-1] - start - len(old)], -1)
    distance = torch.cdist(new, old)
    wide = view[..., distance.argmin(1).to(x.device)]
    if not copy:
        wide = wide * (distance.amin(1) < 1e-3).to(wide)
    return torch.cat([head, wide, tail], -1)


def widened(checkpoint: dict) -> dict:
    """The same policy, critic and optimizers for the wider view."""
    c = {**checkpoint, "walk": dict(checkpoint["walk"])}
    n = len(old_points())
    actor, critic = PROPRIO + 4, CRITIC_SCAN
    for name, start in (("actor_state_dict", actor), ("critic_state_dict", critic)):
        c[name] = dict(c[name])
        for k in ("_mean", "_var", "_std"):
            c[name][f"obs_normalizer.{k}"] = widen(c[name][f"obs_normalizer.{k}"], start, True)
    c["actor_state_dict"]["compress.0.weight"] = widen(
        c["actor_state_dict"]["compress.0.weight"], actor - PROPRIO, False
    )
    c["critic_state_dict"]["mlp.0.weight"] = widen(
        c["critic_state_dict"]["mlp.0.weight"], critic, False
    )
    c["walk"]["query"] = dict(c["walk"]["query"])
    c["walk"]["query"]["net.0.weight"] = widen(c["walk"]["query"]["net.0.weight"], actor, False)
    # The optimizers' running means belong to weights of the same shapes.
    starts = {
        checkpoint["actor_state_dict"]["compress.0.weight"].shape: actor - PROPRIO,
        checkpoint["critic_state_dict"]["mlp.0.weight"].shape: critic,
        checkpoint["walk"]["query"]["net.0.weight"].shape: actor,
    }
    assert len(starts) == 3 and all(s[1] > n for s in starts)

    def optimizer(state: dict) -> dict:
        slots = {
            i: {
                k: widen(v, starts[v.shape], False) if v.shape in starts else v
                for k, v in s.items()
            }
            for i, s in state["state"].items()
        }
        return {**state, "state": slots}

    c["optimizer_state_dict"] = optimizer(c["optimizer_state_dict"])
    c["walk"]["query_opt"] = optimizer(c["walk"]["query_opt"])
    return c


def look(checkpoint: dict, path: str, rounds: int = 60) -> dict:
    """Teach a query head for the whole view where the feet land when the policy walks."""
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

    from sole2.task import WalkEnv, make_env_cfg, make_runner_cfg
    from sole2.walk import WalkCfg

    env = RslRlVecEnvWrapper(WalkEnv(make_env_cfg(2048, WalkCfg()), "cuda:0"))
    runner = MjlabOnPolicyRunner(env, asdict(make_runner_cfg(1, "widen")), None, "cuda:0")
    runner.load(path)
    policy, walk = runner.get_inference_policy("cuda:0"), env.unwrapped.walk
    before, after = walk.query, QueryHead().cuda()
    after.net.load_state_dict(before.net.state_dict())
    with torch.no_grad():  # nearly the same places in the units of the new box
        last, ratio = after.net[-1], (before.extent / after.extent).repeat(LOOKUPS)
        last.weight *= ratio[:, None]
        last.bias.copy_(
            last.bias * ratio + ((before.centre - after.centre) / after.extent).repeat(LOOKUPS)
        )
    opt = torch.optim.Adam(after.parameters(), lr=5e-4)
    with torch.inference_mode():
        obs, _ = env.reset()
    for k in range(rounds):
        with torch.inference_mode():
            for _ in range(24):
                obs, _, _, _ = env.step(policy(obs))
        for _ in range(60):
            data = walk.landings.sample(4096, min_age=12)
            if data is None:
                break
            x, landed, known = (d.clone() for d in data)
            twin = walk.mirror("lookups", landed.flatten(1)).view_as(landed)
            x, landed = torch.cat([x, walk.mirror("query", x)]), torch.cat([landed, twin])
            known = torch.cat([known, known[:, [1, 0, 3, 2]]])
            loss = after.loss(x, landed, known)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if k % 10 == 9:
            x, landed, known = (d.clone() for d in walk.landings.sample(16384, min_age=12))
            with torch.no_grad():
                away = [(q(x) - landed).norm(dim=-1) for q in (before, after)]
            c = x[:, PROPRIO : PROPRIO + 2]
            ahead = (c[:, 1] == 0) & (c[:, 0] > 0)
            text = [
                f"{100 * float(a[on, i][known[on, i]].mean()):.1f}"
                for on in (ahead, ~ahead) for i in (0, 2) for a in away
            ]  # fmt: skip
            print(f"round {k + 1}: mean error (cm) of the old and the new head, next step ahead "
                  f"{text[0]} {text[1]}, the one after {text[2]} {text[3]}; other directions "
                  f"{text[4]} {text[5]}, {text[6]} {text[7]}", flush=True)  # fmt: skip
    env.close()
    cpu = {k: v.cpu() for k, v in after.state_dict().items()}
    return {
        **checkpoint,
        "walk": {**checkpoint["walk"], "query": cpu, "query_opt": opt.state_dict()},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--look", action="store_true")
    a = p.parse_args()
    old = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    assert old["actor_state_dict"]["compress.0.weight"].shape[1] < COARSE + 200, (
        "it is wide already"
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    new = widened(old)
    torch.save(new, a.out)
    if a.look:
        torch.save(look(new, a.out), a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
