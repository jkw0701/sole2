"""PPO on mirrored batches, which also trains the query head (mjlab trains with rsl_rl).

The robot and its task look the same in a mirror, so each walk teaches the policy twice: the
update sees every sample as it was and with left and right exchanged (Mittal et al., 2024).

Training that goes on with other directions can be held by the policy it started from: wherever
that one is good, which is ahead, turning and standing, the new policy pays for its distance.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from sole2.mirror import Mirror
from sole2.policy import COARSE

HOLD = 0.05
"""Loss per unit of the distance (KL divergence) from the policy that training started from."""
OBSTACLE = 0.25
"""Where the map shows ground higher than this above the stance (m), it does not count: the first
policy may not know how to get up there, and staying close to it would keep the new one from learning."""
HOLD_STANDING = 20.0
"""How many times as much it counts for robots that are told to stand. Standing breaks within a few
hundred iterations once the actions have little noise (run ``walk18``: from 0 to 27% that walk off),
and neither the terrain benchmark nor the rewards show it."""


class MirroredBatch:
    """Doubles the batches; takes the place of rsl_rl's ``Symmetry``, which runs the actor twice.

    What rsl_rl adds to its loss as that of the symmetry is here the distance from ``first``.
    """

    use_mirror_loss, mirror_loss_coeff = True, HOLD

    def __init__(self, mirror: Mirror):
        self.mirror, self.first = mirror, None
        self.uneven, self.batches = 0.0, 0

    def augment_batch(self, batch, size: int) -> None:
        seen = batch.observations
        twin = TensorDict({k: self.mirror(k, v) for k, v in seen.items()}, batch_size=size)
        batch.observations = torch.cat([seen, twin])
        batch.actions = torch.cat([batch.actions, self.mirror("action", batch.actions)])
        for name in ("old_actions_log_prob", "values", "advantages", "returns"):
            setattr(batch, name, getattr(batch, name).repeat(2, 1))

    def compute_loss(self, actor, batch, size: int) -> torch.Tensor:
        """Distance from the first policy where the robot stands, turns or walks ahead."""
        mean = actor.output_mean
        with torch.no_grad():  # how much the actions and their mirrored twins differ
            self.uneven += (mean[size:] - self.mirror("action", mean[:size])).square().mean()
            self.batches += 1
        if self.first is None:
            return mean.new_zeros(())
        reading = batch.observations["reading"]
        command, still = reading[:, :3], (reading[:, :3] == 0).all(-1)
        low = reading[:, 4 : 4 + COARSE].amax(-1) < OBSTACLE
        known = (command[:, 1] == 0) & (command[:, 0] >= 0) & (low | still)
        weight = known * torch.where(still, HOLD_STANDING, 1.0)
        with torch.no_grad():
            before = self.first(batch.observations)
        gap = 0.5 * ((mean - before) / self.first.distribution.std_param).square().sum(-1)
        return (gap * weight).sum() / known.sum().clamp(min=1)

    def report(self) -> float:
        """Mean difference between mirrored actions since the last report."""
        uneven, self.uneven, batches, self.batches = self.uneven, 0.0, self.batches, 0
        return float(uneven) / max(batches, 1)


class SolePPO(PPO):
    walk = None

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        alg.walk = walk = env.unwrapped.walk
        walk.mirror = Mirror(env.unwrapped.scene["robot"].joint_names, walk.reader, device)
        alg.symmetry = MirroredBatch(walk.mirror)
        return alg

    def update(self) -> dict[str, float]:
        self.entropy_coef = self.walk.scheduled(self.walk.cfg.entropy)
        self.desired_kl = self.walk.scheduled(self.walk.cfg.step_size)
        losses = super().update()
        losses["distance"], losses["symmetry"] = losses["symmetry"], self.symmetry.report()
        losses["landing"] = self.walk.train_query()
        return losses

    def hold(self) -> None:
        """Keep the present policy as the one that training must not leave behind."""
        actor = self._raw_actor
        with torch.no_grad():  # the last batch's actions cannot be copied, nor are they needed
            actor.distribution.update(
                torch.zeros(1, len(actor.distribution.std_param)).to(self.device)
            )
        self.symmetry.first = deepcopy(actor).eval().requires_grad_(False)

    def save(self) -> dict:
        return {**super().save(), "walk": self.walk.state_dict()}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        self.walk.load_state_dict(loaded_dict["walk"])
        return super().load(loaded_dict, load_cfg, strict)
