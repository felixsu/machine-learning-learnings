"""
Write data/cartpole_starts.csv: the 8 fixed start states every controller is scored on.

The classic task starts the pole almost upright (within +-0.05). That is so
easy that random weights often balance it. These starts are harder: the cart
begins up to 1 m off-centre and the pole up to ~5.7 degrees off vertical,
already moving. A controller has to recover from all eight.

Run:
    python3 make_cartpole_starts.py            # the committed file (seed 7)
"""

import argparse
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def make_starts(n=8, seed=7):
    rng = np.random.default_rng(seed)
    limits = np.array([1.0, 0.5, 0.1, 0.5])    # x (m), x_dot (m/s), theta (rad), theta_dot (rad/s)
    return rng.uniform(-limits, limits, size=(n, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    path = os.path.join(HERE, "data", "cartpole_starts.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "x_dot", "theta", "theta_dot"])
        for row in make_starts(args.n, args.seed):
            w.writerow([f"{v:.4f}" for v in row])
    print(f"wrote {args.n} start states to {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
