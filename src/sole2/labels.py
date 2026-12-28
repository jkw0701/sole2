"""The label model: probability that a foot landing here holds (paper, Sec. 3.1 and B)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from sole2.drops import BLUR, NOMINAL_TOUCHDOWN, patch_points, sole_patch
from sole2.heightgrid import HeightGrid

CLAMP = 0.5


class LabelModel(nn.Module):
    """MLP on 28 heights relative to the stance ground and 5 touchdown values."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(33, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1),
        )  # fmt: skip
        self.register_buffer("nominal", torch.tensor(NOMINAL_TOUCHDOWN))

    def forward(self, patch: torch.Tensor, touchdown: torch.Tensor | None = None) -> torch.Tensor:
        """Logit of holding. ``patch`` is not clamped yet; default touchdown is the nominal one."""
        if touchdown is None:
            touchdown = self.nominal.expand(*patch.shape[:-1], 5)
        return self.net(torch.cat([patch.clamp(-CLAMP, CLAMP), touchdown], -1)).squeeze(-1)

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cuda") -> LabelModel:
        model = cls().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model.eval().requires_grad_(False)


class TerrainLabel:
    """A*: the label read from the true terrain at the nominal touchdown."""

    def __init__(self, model: LabelModel, grid: HeightGrid):
        self.model, self.grid = model, grid
        self.blurred, self.patch = grid.blurred(BLUR), sole_patch(grid.device)

    def __call__(self, where: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
        """Logits for soles centred at ``where`` = (..., [x, y, yaw]) above stance height."""
        patch = self.grid.sample(patch_points(where, self.patch), self.blurred) - z_ref[..., None]
        return self.model(patch)


def auroc(score: torch.Tensor, positive: torch.Tensor) -> float:
    """Area under the ROC curve; ties share their average rank."""
    _, inverse, counts = torch.unique(score.double(), return_inverse=True, return_counts=True)
    last = counts.cumsum(0).double()
    rank = (last - (counts.double() - 1) / 2)[inverse]
    pos = positive.sum().double()
    neg = positive.numel() - pos
    return float((rank[positive].sum() - pos * (pos + 1) / 2) / (pos * neg))
