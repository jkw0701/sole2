"""Average the policies of several checkpoints of one run.

Usage: python scripts/average.py OUT.pt CHECKPOINT...
From one checkpoint to the next a policy gets better on one kind of terrain and worse on another.
The mean of the weights keeps what the last checkpoints have in common. All else, such as the
critic and the curriculum, comes from the last one, so training can go on from the result.
"""

import argparse
from pathlib import Path

import torch


def average(checkpoints: list[dict]) -> dict:
    """The last of ``checkpoints`` with the mean of all their policies."""
    policies = [c["actor_state_dict"] for c in checkpoints]
    mean = {
        k: torch.stack([p[k].double() for p in policies]).mean(0).to(v.dtype)
        if v.is_floating_point()
        else v
        for k, v in policies[-1].items()
    }
    return {**checkpoints[-1], "actor_state_dict": mean}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", nargs="+")
    a = p.parse_args()
    parts = [torch.load(c, map_location="cpu", weights_only=False) for c in a.checkpoints]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(average(parts), a.out)
    print("written", a.out, "from iterations", ", ".join(str(c["iter"]) for c in parts))


if __name__ == "__main__":
    main()
