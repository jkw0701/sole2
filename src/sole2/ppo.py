"""PPO on mirrored batches, which also trains the query head (mjlab trains with rsl_rl).

The robot and its task look the same in a mirror, so each walk teaches the policy twice: the
update sees every sample as it was and with left and right exchanged (Mittal et al., 2024).

Training that goes on with other directions can be held by the policy it started from: wherever
that one is good, which is ahead, turning and standing, the new policy pays for its distance.
On high steps it can follow another policy, a specialist: training on all kinds at once does not
learn to climb them, but it can take that over from one that was trained on nothing else. Then the
first policy leads in all directions, since nothing but the climbing is to change.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from sole2.mirror import Mirror

HOLD = 0.05
"""Loss per unit of the distance (KL divergence) from the policy that training started from."""
HOLD_STANDING = 20.0
"""How many times as much it counts for robots that are told to stand. Standing breaks within a few
hundred iterations once the actions have little noise (run ``walk18``: from 0 to 27% that walk off),
and neither the terrain benchmark nor the rewards show it."""
FOLLOW = 10.0
"""How many times as much the distance counts when a specialist leads on high steps and the first
policy everywhere else. Held only ahead, and only once as much, the new policy lost what it could on
irregular stones and sideways (run ``ledge3``)."""
FOLLOW_CLIMBING = 40.0
"""The same for the specialist. With 10 the new policy still hesitated in front of steps of 0.6 m: it
climbed 62% of them, the specialist 80% (run ``ledge5``)."""


class MirroredBatch:
    """Doubles the batches; takes the place of rsl_rl's ``Symmetry``, which runs the actor twice.

    What rsl_rl adds to its loss as that of the symmetry is here the distance from ``first``.
    """

    use_mirror_loss, mirror_loss_coeff = True, HOLD

    def __init__(self, mirror: Mirror):
        self.mirror, self.first, self.expert = mirror, None, None
        self.uneven, self.batches = 0.0, 0

    def augment_batch(self, batch, size: int) -> None:
        seen = batch.observations
        twin = TensorDict({k: self.mirror(k, v) for k, v in seen.items()}, batch_size=size)
        batch.observations = torch.cat([seen, twin])
        batch.actions = torch.cat([batch.actions, self.mirror("action", batch.actions)])
        for name in ("old_actions_log_prob", "values", "advantages", "returns"):
            setattr(batch, name, getattr(batch, name).repeat(2, 1))

    def compute_loss(self, actor, batch, size: int) -> torch.Tensor:
        """Distance from the first policy where the robot stands, turns or walks ahead. With a
        specialist: from that one where the robot is to climb, from the first one everywhere else."""
        mean = actor.output_mean
        with torch.no_grad():  # how much the actions and their mirrored twins differ
            self.uneven += (mean[size:] - self.mirror("action", mean[:size])).square().mean()
            self.batches += 1
        if self.first is None:
            return mean.new_zeros(())
        seen = batch.observations
        command = seen["reading"][:, :3]
        still = (command == 0).all(-1)
        known = (command[:, 1] == 0) & (command[:, 0] >= 0)
        held = known if self.expert is None else torch.ones_like(known)
        weight = held * torch.where(still, HOLD_STANDING, 1.0 if self.expert is None else FOLLOW)
        with torch.no_grad():
            before = self.first(seen)
            if self.expert is not None:
                climbs = (seen["expert"][:, 0] > 0) & known & ~still
                own = TensorDict({"proprio": seen["proprio"], "reading": seen["expert"][:, 1:]},
                                 batch_size=len(climbs))  # fmt: skip
                before = torch.where(climbs[:, None], self.expert(own), before)
                weight = torch.where(climbs, FOLLOW_CLIMBING, weight)
        gap = 0.5 * ((mean - before) / self.first.distribution.std_param).square().sum(-1)
        return (gap * weight).sum() / held.sum().clamp(min=1)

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
        self.symmetry.first = self._frozen()

    def follow(self) -> None:
        """Keep the present policy as the specialist for high steps."""
        self.symmetry.expert = self._frozen()
        self.walk.forget()  # which levels it has mastered: the new policy has not

    def _frozen(self):
        actor = self._raw_actor
        with torch.no_grad():  # the last batch's actions cannot be copied, nor are they needed
            actor.distribution.update(
                torch.zeros(1, len(actor.distribution.std_param)).to(self.device)
            )
        return deepcopy(actor).eval().requires_grad_(False)

    def save(self) -> dict:
        return {**super().save(), "walk": self.walk.state_dict()}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        self.walk.load_state_dict(loaded_dict["walk"])
        return super().load(loaded_dict, load_cfg, strict)
