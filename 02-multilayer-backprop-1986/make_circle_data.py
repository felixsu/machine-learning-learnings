"""
Generate data/circle.csv: 300 random points in a square, labelled 1 if they
fall inside a circle and 0 if outside.

This is a "synthetic" (made-up) dataset. It's useful because we know the true
answer is a circle, so we can see whether the network discovers a round
boundary on its own. No straight line can separate inside from outside.

The file is already included. You only need to run this to regenerate it or
to experiment (e.g. change RADIUS or N):
    python3 make_circle_data.py
"""

import csv
import os
import random

N = 300            # number of points
RADIUS = 0.7       # circle radius (the square goes from -1 to 1)
SEED = 1986        # fixed seed, so everyone gets the same file

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    rng = random.Random(SEED)
    path = os.path.join(HERE, "data", "circle.csv")
    inside = 0
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "label"])
        for _ in range(N):
            x, y = round(rng.uniform(-1, 1), 3), round(rng.uniform(-1, 1), 3)
            label = 1 if x * x + y * y < RADIUS * RADIUS else 0
            inside += label
            writer.writerow([x, y, label])
    print(f"Wrote {N} points to {path}: {inside} inside the circle, {N - inside} outside.")


if __name__ == "__main__":
    main()
