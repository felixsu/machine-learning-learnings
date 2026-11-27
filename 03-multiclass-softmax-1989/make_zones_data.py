"""
Generate `data/three_zones.csv`: a 2D bullseye dataset with THREE nested zones.

Lesson 02's `circle.csv` had two labels: inside (1) and outside (0).
Here we split the square [-1, 1] x [-1, 1] into THREE concentric territories:

  label 0 ("core")  : distance from centre <  0.42
  label 1 ("ring")  : 0.42 <= distance     <  0.78
  label 2 ("outer") : distance             >= 0.78

A linear classifier (no hidden layer) can only slice the plane into straight
pie-like wedges, so it fails badly (~50%). A multi-layer network with hidden
neurons fences off both circular boundaries at once (~95%+).
"""

import csv
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "data", "three_zones.csv")

R_CORE = 0.42
R_RING = 0.78


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    rng = random.Random(42)
    rows = []
    # Sample balanced points across the three concentric zones so random
    # guessing is ~33.3% rather than dominated by the outer corners.
    quotas = {0: 80, 1: 80, 2: 80}
    counts = {0: 0, 1: 0, 2: 0}

    while any(counts[c] < quotas[c] for c in quotas):
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        r = math.hypot(x, y)
        label = 0 if r < R_CORE else (1 if r < R_RING else 2)
        if counts[label] < quotas[label]:
            counts[label] += 1
            rows.append((round(x, 4), round(y, 4), label))

    rng.shuffle(rows)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "zone"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} points to {OUT_PATH} (counts={counts})")


if __name__ == "__main__":
    main()
