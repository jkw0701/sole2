"""Train the SOLE encoder on random sensor walks over the training terrain (paper, Sec. K).

Usage: python scripts/train_encoder.py NAME [--steps 22000] [--still 16000] [--walks 32]
Writes outputs/encoders/NAME/{encoder.pt, log.json}. The first ``--still`` steps hold the
rig still within each sweep and start from an empty memory every 2 s. The rest let the rig
move, use a lower learning rate and keep the memory: a walk goes on from one training step
to the next for 20 s on average, with long stops. Trained on 2 s alone, the memory decays
within 5 to 10 s of standing.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sole2 import terrain
from sole2.drops import HOLD, DropSim
from sole2.encoder import Encoder, weights
from sole2.heightgrid import HeightGrid
from sole2.labels import LabelModel, TerrainLabel, auroc
from sole2.maps import NX, NY, RES, X0, Y0
from sole2.odometry import OdometryNoise
from sole2.rig import SWEEPS, Rig
from sole2.sensors import VOXEL_NX, VOXEL_NY, VOXEL_X0, VOXEL_XY, VOXEL_Y0, Sensors

STANDING = 0.76
QUERIES = 256
ASIDE = 0.4
"""Share of the walks that go sideways or back."""


def make_rig(names, levels, seeds, walks: int) -> tuple[Rig, HeightGrid, torch.Tensor]:
    tiles = terrain.load(names, levels, seeds)
    grid = HeightGrid.from_tiles(tiles)
    label = TerrainLabel(LabelModel.load("outputs/labels/label_model.pt"), grid)
    centres = torch.tensor(tiles.centres.reshape(-1, 2), device="cuda").float()
    return Rig(label, centres, walks), grid, centres


def touchdowns(*shape: int) -> torch.Tensor:
    """The label model's training distribution (see DropSim.sample)."""
    low = torch.tensor([-0.2, -0.2, -0.6, -0.15, -0.15], device="cuda")
    high = torch.tensor([0.5, 0.2, -0.05, 0.15, 0.15], device="cuda")
    return low + (high - low) * torch.rand(*shape, 5, device="cuda")


class Stream:
    """The rig's walks with their sensors, odometry errors and the encoder's memory."""

    def __init__(self, rig: Rig, sensors: Sensors):
        self.rig, self.sensors, self.odometry = rig, sensors, OdometryNoise(rig.n)
        self.state: torch.Tensor | None = None
        self.rest = torch.zeros(rig.n, dtype=torch.bool, device="cuda")

    def begin(self, encoder: Encoder, new: torch.Tensor | None = None) -> None:
        """Walks in the mask ``new`` (default: all) start with other sensors and no memory."""
        new = torch.ones_like(self.rest) if new is None or self.state is None else new
        ids = new.nonzero()[:, 0]
        self.sensors.reset(ids)
        self.odometry.reset(ids)
        empty = encoder.start(self.rig.n)
        old = empty if self.state is None else self.state.detach()
        self.state = torch.where(new[:, None, None, None], empty, old)

    def go_on(self, encoder: Encoder) -> None:
        """Another 2 s for all walks; one in ten ends and a new one takes its place."""
        n = self.rig.n
        new = torch.rand(n, device="cuda") < 0.1
        new = torch.ones_like(new) if self.state is None else new | ~self.rig.inside()
        stop = torch.where(self.rest & ~new, 0.7, 0.15)
        self.rest = torch.rand(n, device="cuda") < stop
        self.rig.draw(onward=~new, rest=self.rest, aside=ASIDE)
        self.begin(encoder, new)

    def look(self, encoder: Encoder, k: int) -> torch.Tensor:
        """The encoder's features after sweep ``k``."""
        ids = torch.arange(self.rig.n, device="cuda")
        counts = self.sensors.render(ids, self.rig.poses(k))
        motion = self.odometry(self.rig.motion(k) if k else torch.zeros(self.rig.n, 4).cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            counts = counts.to(memory_format=torch.channels_last)
            features, self.state = encoder(counts, motion, self.state)
        return features


def losses(encoder: Encoder, stream: Stream) -> tuple[torch.Tensor, dict]:
    rig, total = stream.rig, {"height": 0.0, "sigma": 0.0, "hold": 0.0}
    n = rig.n
    # Sizes and lower corners: what the policy reads, and the whole grid.
    read = torch.tensor([[NX * RES, NY * RES], [X0, Y0]], device="cuda")
    whole = [[VOXEL_NX * VOXEL_XY, VOXEL_NY * VOXEL_XY], [VOXEL_X0, VOXEL_Y0]]
    whole = torch.tensor(whole, device="cuda")
    for k in range(1, SWEEPS + 1):
        features = stream.look(encoder, k)
        true = rig.heights(k).clamp(-1.0, 1.0)
        # Half of the soles where the policy looks, half anywhere on the map.
        near = torch.rand(n, QUERIES, 1, device="cuda") < 0.5
        u = torch.rand(n, QUERIES, 2, device="cuda")
        points = torch.where(near, read[0] * u + read[1], whole[0] * u + whole[1])
        wide = torch.rand(n, QUERIES, device="cuda") < 0.25
        yaw = torch.where(
            wide,
            math.pi * (2 * torch.rand(n, QUERIES, device="cuda") - 1),
            0.35 * torch.randn(n, QUERIES, device="cuda"),
        )
        nominal = torch.rand(n, QUERIES, 1, device="cuda") < 0.3
        u0 = torch.where(nominal, encoder_nominal(rig), touchdowns(n, QUERIES))
        hold = rig.affordance(k, points, yaw, u0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            height, log_var = encoder.heights(features)
            logit = encoder.affordance(features, points, yaw, u0)
        height, log_var, logit = height.float(), log_var.float(), logit.float()
        # In units of 10 cm, linear beyond 2 cm.
        total["height"] += F.smooth_l1_loss(10 * height, 10 * true, beta=0.2)
        gap = (height.detach() - true).square()
        total["sigma"] += 0.5 * (gap * torch.exp(-log_var) + log_var).mean()
        total["hold"] += F.binary_cross_entropy_with_logits(logit, hold)
    total = {k: v / SWEEPS for k, v in total.items()}
    loss = total["height"] + 0.1 * total["sigma"] + total["hold"]
    return loss, {k: float(v.detach()) for k, v in total.items()}


def encoder_nominal(rig: Rig) -> torch.Tensor:
    return rig.label.model.nominal


class Exam:
    """Held-out drops, seen through walks that end next to them."""

    def __init__(self, names, count: int = 8192, walks: int = 64):
        self.rig, grid, centres = make_rig(names, (1, 3, 5, 7, 9, 10), (2000,), walks)
        rng = torch.Generator("cuda").manual_seed(7)
        sim = DropSim(grid, count)
        tile = torch.randint(len(centres), (count,), device="cuda", generator=rng)
        xy = centres[tile] + (torch.rand(count, 2, device="cuda", generator=rng) - 0.5) * 7.0
        self.drops = sim.sample(xy, rng)
        self.stream = Stream(self.rig, Sensors(grid, walks, STANDING))
        # Upper bound: the label model on the true terrain.
        score = self.rig.label.model(self.drops.patch, self.drops.touchdown)
        self.best = auroc(score, self.drops.outcome == HOLD)
        self.count, self.walks = count, walks

    @torch.no_grad()
    def __call__(
        self, encoder: Encoder, batches: int = 24, stand: int = 0, back: bool = False
    ) -> dict[str, float]:
        """``stand`` sweeps of standing where the walk starts come first.

        With ``back`` the robots walk backwards and the drops are behind them.
        """
        encoder.eval()
        n, score, good, error, cover = self.walks, [], [], [], []
        for b in range(batches):
            pick = torch.arange(b * n, (b + 1) * n, device="cuda") % self.count
            drop = {
                k: getattr(self.drops, k)[pick] for k in ("where", "touchdown", "outcome", "z_ref")
            }
            yaw = 2 * math.pi * torch.rand(n, device="cuda")
            ahead = torch.rand(n, 2, device="cuda") * torch.tensor([0.8, 0.5], device="cuda")
            ahead += torch.tensor([0.0, -0.25], device="cuda")
            ahead = -ahead if back else ahead
            c, s = torch.cos(yaw), torch.sin(yaw)
            there = torch.stack(
                [c * ahead[:, 0] - s * ahead[:, 1], s * ahead[:, 0] + c * ahead[:, 1]], -1
            )
            last = torch.full((n,), SWEEPS, device="cuda")
            way = math.pi if back else None
            self.rig.draw(drop["where"][:, :2] - there, yaw, drop["z_ref"], last, way=way)
            self.stream.begin(encoder)
            for k in [0] * stand + list(range(1, SWEEPS + 1)):
                features = self.stream.look(encoder, k)
            sole = drop["where"][:, 2] - yaw
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = encoder.affordance(
                    features, ahead[:, None], sole[:, None], drop["touchdown"][:, None]
                )
                height, log_var = encoder.heights(features)
            score.append(logit[:, 0].float())
            good.append(drop["outcome"] == HOLD)
            true = self.rig.heights(SWEEPS)
            close = encoder.centres.norm(dim=-1) < 1.0
            close &= (encoder.centres[..., 0] < 0) | (not back)
            gap = (height.float() - true)[:, close].abs()
            error.append(gap.mean())
            cover.append((gap < 1.645 * torch.exp(0.5 * log_var[:, close].float())).float().mean())
        encoder.train()
        return {
            "auroc": auroc(torch.cat(score), torch.cat(good)),
            "label_auroc": self.best,
            "height_error_cm": 100 * float(torch.stack(error).mean()),
            "within_90": float(torch.stack(cover).mean()),
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=22000)
    p.add_argument("--still", type=int, default=16000)
    p.add_argument("--walks", type=int, default=32)
    p.add_argument("--exam", type=int, default=1000, help="steps between tests")
    p.add_argument("--resume")
    a = p.parse_args()
    out = Path("outputs/encoders") / a.name
    out.mkdir(parents=True, exist_ok=bool(a.resume))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    kinds = [k for k in terrain.TRAIN]
    rig, grid, _ = make_rig(kinds, range(1, terrain.LEVELS + 1), (0, 1, 2, 3), a.walks)
    stream = Stream(rig, Sensors(grid, a.walks, STANDING))
    exam = Exam(terrain.HELD_OUT)
    encoder, first, log = Encoder().cuda().to(memory_format=torch.channels_last), 0, []
    if a.resume:
        encoder.load_state_dict(weights(a.resume))
        first = a.still
    encoder.compile()
    opt = torch.optim.AdamW(encoder.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    start, sums = time.time(), {}
    for step in range(first, a.steps):
        moving = step >= a.still
        begin, end, peak = (a.still, a.steps, 3e-4) if moving else (0, a.still, 1e-3)
        progress = (step - begin) / max(end - begin, 1)
        warm = min(1.0, (step - begin + 1) / 200)
        for g in opt.param_groups:
            g["lr"] = peak * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))
        with torch.no_grad():
            if moving:
                stream.go_on(encoder)
            else:
                rig.draw(moving=False, aside=ASIDE)
                stream.begin(encoder)
        loss, parts = losses(encoder, stream)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        if (step + 1) % 100 == 0:
            mean = {k: round(v / 100, 4) for k, v in sums.items()}
            pace = (time.time() - start) / (step + 1 - first)
            print(f"step {step + 1:6d}  {mean}  {pace * 1e3:.0f} ms/step", flush=True)
            sums = {}
        if (step + 1) % a.exam == 0 or step + 1 == a.steps:
            result = {"step": step + 1, **exam(encoder)}
            late = exam(encoder, batches=4, stand=100)
            result |= {f"{k}_after_10_s": late[k] for k in ("auroc", "height_error_cm")}
            behind = exam(encoder, batches=8, back=True)
            result |= {f"{k}_back": behind[k] for k in ("auroc", "height_error_cm")}
            log.append(result)
            print("held out:", {k: round(v, 4) for k, v in result.items()}, flush=True)
            encoder.save(out / "encoder.pt")
            (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
