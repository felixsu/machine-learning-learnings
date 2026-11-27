"""
Why starting weights must shrink by `1 / sqrt(n_inputs)` as inputs grow.

In Lesson 02 (`2` inputs), picking random starting weights between `-1` and `+1`
worked fine: summing 2 small numbers kept `z` near `0`, right in the steep middle
of the sigmoid S-curve (`slope = 0.25`).

What happens as we move from:
  * 2 inputs   (2D Iris / XOR)
  * 4 inputs   (all 4 Iris measurements)
  * 15 inputs  (tiny 3x5 pixel grid)
  * 100 inputs (hidden layer)
  * 784 inputs (Lesson 04's 28x28 MNIST digits)?

Without scaling, summing hundreds of random numbers sends `z` flying out to
`-15` or `+15`, slamming `sigmoid(z)` into `0.0000` or `1.0000` where its slope
`s * (1 - s)` is nearly ZERO! Scaling by `1 / sqrt(n_inputs)` keeps `z` calm at
every dimension.

Run:
    python3 weight_scaling_demo.py
"""

import argparse
from html import escape as esc
import os
import numpy as np

from matrix_mlp import sigmoid, sigmoid_slope

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_SVG = os.path.join(HERE, "docs", "images", "weight_scaling.svg")
DIMS = [2, 4, 15, 100, 784]


def measure_regime(n_inputs, scaled, seed=1, n_trials=2000):
    rng = np.random.default_rng(seed)
    # Typical active inputs in [0, 1] (roughly half on, like pixels or features)
    X = rng.uniform(0.0, 1.0, size=(n_trials, n_inputs))
    if scaled:
        W = rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs,))
    else:
        W = rng.uniform(-1.0, 1.0, size=(n_inputs,))
    # Repeat over 200 random neurons to get stable averages
    W_many = (
        rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs, 200))
        if scaled
        else rng.uniform(-1.0, 1.0, size=(n_inputs, 200))
    )
    Z = X @ W_many
    S = sigmoid(Z)
    slopes = sigmoid_slope(S)
    mean_abs_z = float(np.mean(np.abs(Z)))
    sat_frac = float(np.mean((S < 0.02) | (S > 0.98)))
    mean_slope = float(np.mean(slopes))
    return mean_abs_z, sat_frac, mean_slope


def write_scaling_svg(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 680, 320
    pad_l, pad_r, pad_t, pad_b = 64, 28, 70, 52
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    group_w = pw / len(rows)
    bar_w = 28

    def sy(slope_val):
        return pad_t + (1.0 - slope_val / 0.25) * ph

    bars = []
    for y_tick in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        gy = sy(y_tick)
        bars.append(f'<line class="grid" x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}"/>')
        bars.append(f'<text class="ax" x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end">{y_tick:.2f}</text>')

    for idx, r in enumerate(rows):
        cx = pad_l + (idx + 0.5) * group_w
        y_un = sy(r["unscaled_slope"])
        y_sc = sy(r["scaled_slope"])
        h_un = max(2.0, pad_t + ph - y_un)
        h_sc = max(2.0, pad_t + ph - y_sc)
        bars.append(f'<rect class="bad" x="{cx - bar_w - 3:.1f}" y="{y_un:.1f}" width="{bar_w}" height="{h_un:.1f}" rx="3"/>')
        bars.append(f'<rect class="good" x="{cx + 3:.1f}" y="{y_sc:.1f}" width="{bar_w}" height="{h_sc:.1f}" rx="3"/>')
        bars.append(f'<text class="val" x="{cx - bar_w / 2 - 3:.1f}" y="{y_un - 5:.1f}" text-anchor="middle">{r["unscaled_slope"]:.3f}</text>')
        bars.append(f'<text class="val" x="{cx + bar_w / 2 + 3:.1f}" y="{y_sc - 5:.1f}" text-anchor="middle">{r["scaled_slope"]:.3f}</text>')
        bars.append(f'<text class="ax" x="{cx:.1f}" y="{pad_t + ph + 20}" text-anchor="middle">{r["n"]} inputs</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Average sigmoid slope on step 1 for unscaled weights versus 1 over square root of n scaled weights">
<style>
  svg {{
    --surface: #fcfcfb; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --good: #2a78d6; --bad: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --good: #3987e5; --bad: #e66767;
    }}
  }}
  .title {{ font-size: 15.5px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .ax {{ font-size: 11.5px; fill: var(--muted); }}
  .val {{ font-size: 10.5px; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grid {{ stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 4; }}
  .good {{ fill: var(--good); }}
  .bad {{ fill: var(--bad); }}
</style>
<text class="title" x="{pad_l}" y="26">{esc("Step-1 sigmoid responsiveness (average slope s × (1 − s), max possible = 0.25)")}</text>
<text class="sub" x="{pad_l}" y="46">{esc("Red (left) = unscaled uniform(−1, +1) weights   ·   Blue (right) = scaled normal(0, 1/√n) weights")}</text>
{chr(10).join(bars)}
<text class="ax" transform="translate(16,{pad_t + ph / 2:.1f}) rotate(-90)" text-anchor="middle">Average sigmoid slope</text>
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-svg", action="store_true", help="skip writing docs/images/weight_scaling.svg")
    args = parser.parse_args()

    print("=" * 78)
    print(" WHY STARTING WEIGHTS SCALE BY `1 / sqrt(n_inputs)`")
    print("=" * 78)
    print(" Healthy sigmoid slope is ~0.20..0.25. Near 0.00 means saturated (frozen)!\n")
    print("  Inputs | Unscaled uniform(-1..+1)           | Scaled normal(0, 1/sqrt(n))")
    print("       n | avg |z|   saturated   avg slope    | 1/sqrt(n)   avg |z|   saturated   avg slope")
    print("  -------+------------------------------------+--------------------------------------------")

    rows = []
    for n in DIMS:
        uz, usat, uslope = measure_regime(n, scaled=False)
        sz, ssat, sslope = measure_regime(n, scaled=True)
        rows.append({
            "n": n,
            "unscaled_z": uz,
            "unscaled_sat": usat,
            "unscaled_slope": uslope,
            "scaled_z": sz,
            "scaled_sat": ssat,
            "scaled_slope": sslope,
        })
        print(f"  {n:6d} | {uz:6.2f}     {usat:6.1%}      {uslope:7.4f}     |  {1/np.sqrt(n):7.4f}    {sz:6.2f}     {ssat:6.1%}      {sslope:7.4f}")

    if not args.no_svg:
        write_scaling_svg(rows, OUT_SVG)
        print(f"\n Saved {os.path.relpath(OUT_SVG, HERE)}")


if __name__ == "__main__":
    main()
