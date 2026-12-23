"""Drop feet on the training terrain and fit the label model.

Usage: python scripts/train_labels.py [OUT_DIR]
"""

import json
import sys
import time
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from sole2 import terrain
from sole2.contact import SOLE_POINTS
from sole2.drops import FALL, HOLD, OUTCOMES, DropSim
from sole2.heightgrid import HeightGrid
from sole2.labels import LabelModel, auroc

TRAIN_SEEDS, VALID_SEED = range(8), 1000
DROPS_PER_SEED = 1_000_000
NWORLD = 32768
EPOCHS, BATCH, LR = 30, 8192, 1e-3
JITTER = 0.05


def drops(seed: int, count: int = DROPS_PER_SEED) -> dict[str, torch.Tensor]:
    """``count`` drops on all training kinds and levels of one terrain seed."""
    tiles = terrain.load(terrain.TRAIN, range(1, terrain.LEVELS + 1), [seed])
    grid = HeightGrid.from_tiles(tiles)
    sim, rng = DropSim(grid, NWORLD), torch.Generator("cuda").manual_seed(seed)
    centres = torch.tensor(tiles.centres.reshape(-1, 2), dtype=torch.float32, device="cuda")
    kind = torch.tensor(tiles.kind.reshape(-1), device="cuda")
    sole = torch.tensor(SOLE_POINTS, device="cuda")[:, :2] - sim.centre[:2]
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("patch", "touchdown", "outcome", "kind", "rule")}  # fmt: skip
    for _ in range(-(-count // NWORLD)):
        t = torch.randint(len(centres), (NWORLD,), device="cuda", generator=rng)
        xy = centres[t] + (torch.rand(NWORLD, 2, device="cuda", generator=rng) - 0.5) * 7.2
        d = sim.sample(xy, rng)
        # A plain geometric rule on the exact terrain, for comparison: share of the sole within
        # 2 cm of its highest support, and no more than 25 cm below the stance ground.
        c, s = torch.cos(d.where[:, 2:]), torch.sin(d.where[:, 2:])
        p = torch.stack([c * sole[:, 0] - s * sole[:, 1], s * sole[:, 0] + c * sole[:, 1]], -1)
        z = grid.sample(d.where[:, None, :2] + p) - d.z_ref[:, None]
        top = z.amax(1, keepdim=True)
        rule = (z > top - 0.02).float().mean(1) - (top[:, 0] < -0.25).float()
        for k, v in zip(parts, (d.patch, d.touchdown, d.outcome, kind[t], rule), strict=True):
            parts[k].append(v)
    return {k: torch.cat(v)[:count] for k, v in parts.items()}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/labels")
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    sets = [drops(s) for s in TRAIN_SEEDS]
    data = {k: torch.cat([s[k] for s in sets]) for k in ("patch", "touchdown", "outcome")}
    valid = drops(VALID_SEED)
    n = len(data["outcome"])
    share = [round(100 * float((data["outcome"] == k).float().mean()), 1) for k in range(4)]
    print(f"{n:,} drops in {time.time() - start:.0f} s:", dict(zip(OUTCOMES, share, strict=True)))

    torch.manual_seed(0)
    model, start = LabelModel().cuda(), time.time()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4, fused=True)
    steps = EPOCHS * (n // BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    target = (data["outcome"] == HOLD).float()
    for epoch in range(EPOCHS):
        total = torch.zeros((), device="cuda")
        for i in torch.randperm(n, device="cuda")[: n // BATCH * BATCH].view(-1, BATCH):
            jitter = (torch.rand(BATCH, 1, device="cuda") * 2 - 1) * JITTER
            loss = bce(model(data["patch"][i] - jitter, data["touchdown"][i]), target[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.detach()
        if epoch % 5 == 4:
            print(f"epoch {epoch + 1}: loss {float(total) / (n // BATCH):.4f}", flush=True)

    model.eval().requires_grad_(False)
    hold = valid["outcome"] == HOLD
    logit = model(valid["patch"], valid["touchdown"])
    prob = torch.sigmoid(logit)
    order = torch.sort(logit).values
    bad, good = torch.sort(logit[~hold]).values, torch.sort(logit[hold]).values
    at95 = bad[int(0.95 * len(bad))]
    at10 = good[int(0.10 * len(good))]
    report = {
        "train_drops": n,
        "outcomes_percent": dict(zip(OUTCOMES, share, strict=True)),
        "parameters": sum(p.numel() for p in model.parameters()),
        "auroc": auroc(logit, hold),
        "auroc_at_nominal_touchdown": auroc(model(valid["patch"]), hold),
        "auroc_with_zref_5cm_off": auroc(
            model(valid["patch"] + 0.05 * torch.sign(torch.randn(len(hold), 1, device="cuda")),
                  valid["touchdown"]), hold),
        "auroc_support_rule_on_exact_terrain": auroc(valid["rule"], hold),
        "good_rejected_to_catch_95_percent_of_failures": float((good < at95).float().mean()),
        "failures_missed_when_rejecting_10_percent_of_good": float((bad > at10).float().mean()),
        "calibration": [
            [round(float(prob[m].mean()), 3), round(float(hold[m].float().mean()), 3)]
            for lo in (0.0, 0.2, 0.4, 0.6, 0.8)
            if (m := (prob >= lo) & (prob < lo + 0.2)).any()
        ],
        "auroc_by_kind": {
            terrain.ALL[k]: round(auroc(logit[m], hold[m]), 3)
            for k in valid["kind"].unique().tolist()
            if 0 < (~hold[m := valid["kind"] == k]).sum()
        },
        "falls_rated_above_half": float((prob[valid["outcome"] == FALL] > 0.5).float().mean()),
        "logit_percentiles_1_50_99": [
            round(float(order[int(q * (len(order) - 1))]), 2) for q in (0.01, 0.5, 0.99)
        ],
        "training_seconds": round(time.time() - start),
    }  # fmt: skip
    model.save(out / "label_model.pt")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
