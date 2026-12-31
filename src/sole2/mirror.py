"""Left and right exchanged in everything that the networks read and write."""

from __future__ import annotations

import torch

from sole2.policy import HISTORY, LOOKUPS, Reader

Block = tuple[torch.Tensor, torch.Tensor]
"""Where each value of the mirrored vector comes from, and its sign."""


def _signs(*signs: float) -> Block:
    return torch.arange(len(signs)), torch.tensor(signs, dtype=torch.float)


def _points(points: torch.Tensor) -> Block:
    """One value at each of the points (n, 2), which are the same in the mirror."""
    points = points.cpu()
    index = torch.cdist(points * torch.tensor([1.0, -1.0]), points).argmin(1)
    return index, torch.ones(len(points))


def _join(*blocks: Block) -> Block:
    start, index = 0, []
    for i, _ in blocks:
        index.append(i + start)
        start += len(i)
    return torch.cat(index), torch.cat([s for _, s in blocks])


def _pair(block: Block) -> Block:
    """The same block for the left foot and then for the right one."""
    i, s = block
    return torch.cat([i + len(i), i]), torch.cat([s, s])


def _joints(names: tuple[str, ...]) -> Block:
    """Joints that roll or yaw turn the other way in the mirror."""
    other = {"left": "right", "right": "left"}
    twins = ["_".join(other.get(part, part) for part in name.split("_")) for name in names]
    index = torch.tensor([names.index(t) for t in twins])
    return index, torch.tensor([-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in names])


class Mirror:
    """Mirrors what the networks read and write; each name stands for one kind of vector."""

    def __init__(self, joint_names: tuple[str, ...], reader: Reader, device: str | torch.device):
        one, joints = _signs(1), _joints(tuple(joint_names))
        planar, vector, spin = _signs(1, -1), _signs(1, -1, 1), _signs(-1, 1, -1)
        command = _signs(1, -1, -1)
        coarse, inner = _points(reader.coarse), _points(reader.spots[reader.inner])
        frame = _join(spin, vector, joints, joints, joints)
        proprio = _join(*[frame] * HISTORY)
        glimpse = _join(planar, _points(reader.stencil), one, one)
        patch = _join(inner, inner, inner, planar, planar, planar, one, one, one)
        lookups = _join(*[_pair(planar)] * (LOOKUPS // 2))
        blocks = {
            "action": joints,
            "proprio": proprio,
            "reading": _join(
                command, one, coarse, *[_pair(glimpse)] * (LOOKUPS // 2), _pair(patch)
            ),
            "query": _join(proprio, command, one, coarse),
            "lookups": lookups,
            # The order of Walk.privileged, then friction and delay.
            "critic": _join(
                command, vector, spin, vector, joints, joints, joints, one, _pair(planar),
                _pair(one), _pair(vector), *[_pair(one)] * 6, _pair(inner), coarse, lookups,
                one, one,
            ),
        }  # fmt: skip
        blocks["expert"] = _join(one, blocks["reading"])  # Walk.expert_reading
        self.blocks = {k: (i.to(device), s.to(device)) for k, (i, s) in blocks.items()}

    def __call__(self, name: str, x: torch.Tensor) -> torch.Tensor:
        index, sign = self.blocks[name]
        return x[..., index] * sign
