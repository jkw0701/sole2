"""Export a policy and an encoder for the robot.

Usage: python scripts/export.py CHECKPOINT OUT_DIR [--encoder ENCODER.pt]
"""

import argparse

from sole2.deploy import export

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--encoder")
    a = p.parse_args()
    export(a.checkpoint, a.encoder, a.out)
    print("written", a.out)
