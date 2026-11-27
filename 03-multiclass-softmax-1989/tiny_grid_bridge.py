"""
The Finale Bridge to Lesson 04: Unrolling Tiny 3x5 Pixel Grids into Numbers!

Before jumping to 60,000 binary 28x28 MNIST images (784 inputs, 79,510 weights)
in Lesson 04, watch the EXACT SAME `MatrixSoftmaxNetwork` read tiny 3 x 5
ASCII drawings of digits `0`, `1`, and `2`:

  * A 3 x 5 picture is just 15 brightness numbers unrolled row by row.
  * `15 inputs -> 6 hidden neurons -> 3 softmax outputs` has only **117 weights**
    total — small enough to inspect every single stroke detector right here!

Run:
    python3 tiny_grid_bridge.py
"""

import argparse
from html import escape as esc
import os
import numpy as np

from matrix_mlp import MatrixSoftmaxNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_SVG = os.path.join(HERE, "docs", "images", "tiny_grid_strokes.svg")

PROTOTYPES = {
    0: [
        "###",
        "#.#",
        "#.#",
        "#.#",
        "###",
    ],
    1: [
        ".#.",
        "##.",
        ".#.",
        ".#.",
        "###",
    ],
    2: [
        "###",
        "..#",
        "###",
        "#..",
        "###",
    ],
}


def rows_to_vec(rows):
    return np.array([1.0 if ch == "#" else 0.0 for line in rows for ch in line], dtype=np.float64)


def make_tiny_dataset(n_per_class_train=60, n_per_class_test=20, seed=42):
    """Create smudged / faded 3x5 drawings of 0, 1, and 2."""
    rng = np.random.default_rng(seed)
    base = {d: rows_to_vec(lines) for d, lines in PROTOTYPES.items()}

    def sample_split(n_each):
        X, y = [], []
        for digit in (0, 1, 2):
            proto = base[digit]
            for _ in range(n_each):
                img = proto.copy()
                # Faint ink jitter + occasional stray smudge or missing pixel
                img = np.clip(img * rng.uniform(0.65, 1.0, size=15) + rng.uniform(0.0, 0.22, size=15), 0.0, 1.0)
                flip_pixel = int(rng.integers(0, 15))
                if rng.random() < 0.45:
                    img[flip_pixel] = 1.0 - img[flip_pixel] * 0.85
                X.append(np.round(img, 2))
                y.append(digit)
        perm = rng.permutation(len(X))
        return np.asarray(X)[perm], np.asarray(y, dtype=np.int64)[perm]

    return sample_split(n_per_class_train), sample_split(n_per_class_test)


def ascii_3x5(vec):
    shades = " .:+*#"
    grid = vec.reshape(5, 3)
    out = []
    for r in range(5):
        line = "".join(shades[min(5, int(round(v * 5)))] * 2 for v in grid[r])
        out.append(line)
    return out


def ascii_weight_3x5(w_col):
    scale = max(1e-6, float(np.max(np.abs(w_col))))
    grid = w_col.reshape(5, 3)
    out = []
    for r in range(5):
        cells = []
        for c in range(3):
            v = grid[r, c] / scale
            if v > 0.35:
                cells.append("++")
            elif v > 0.12:
                cells.append("..")
            elif v < -0.35:
                cells.append("--")
            else:
                cells.append("  ")
        out.append("".join(cells))
    return out


def write_tiny_strokes_svg(net, test_acc, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 680, 275
    cell = 22
    tw, th = 3 * cell, 5 * cell
    gap = 34
    left = 36
    top = 86

    scale = max(1e-6, float(np.max(np.abs(net.w_hidden))))
    parts = []
    for j in range(net.n_hidden):
        ox = left + j * (tw + gap)
        votes = net.w_out[j]
        best_d = int(np.argmax(votes))
        parts.append(f'<text class="ptitle" x="{ox + tw / 2:.1f}" y="{top - 22}" text-anchor="middle">h{j + 1}</text>')
        parts.append(f'<text class="vsub" x="{ox + tw / 2:.1f}" y="{top - 7}" text-anchor="middle">votes {votes[best_d]:+.1f} for "{best_d}"</text>')
        parts.append(f'<rect class="bg" x="{ox}" y="{top}" width="{tw}" height="{th}"/>')

        grid = net.w_hidden[:, j].reshape(5, 3)
        for r in range(5):
            for c in range(3):
                v = float(np.clip(grid[r, c] / scale, -1.0, 1.0))
                if abs(v) < 0.08:
                    continue
                cls = "pos" if v > 0 else "neg"
                parts.append(
                    f'<rect class="{cls}" x="{ox + c * cell + 1}" y="{top + r * cell + 1}" '
                    f'width="{cell - 2}" height="{cell - 2}" fill-opacity="{abs(v):.2f}" rx="3"/>'
                )
        parts.append(f'<rect class="frame" x="{ox}" y="{top}" width="{tw}" height="{th}"/>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Six 3 by 5 hidden stroke detectors learned by a 117-weight softmax network">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #d5d4ce;
    --ink: #0b0b0b; --muted: #52514e; --pos: #2a78d6; --neg: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #3a3a36;
      --ink: #f0efec; --muted: #c3c2b7; --pos: #3987e5; --neg: #e66767;
    }}
  }}
  .title {{ font-size: 15.5px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .ptitle {{ font-size: 13px; font-weight: 700; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .vsub {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .bg {{ fill: var(--canvas); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .pos {{ fill: var(--pos); }}
  .neg {{ fill: var(--neg); }}
</style>
<text class="title" x="{left}" y="26">{esc(f"Tiny 3×5 digit bridge (15 pixels → 6 hidden → 3 classes, 117 weights, {test_acc:.1%} test accuracy)")}</text>
<text class="sub" x="{left}" y="46">{esc("Blue = ink here votes FOR firing   ·   Red = ink here votes AGAINST firing   ·   Next stop: 28×28 MNIST in Lesson 04!")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-svg", action="store_true", help="skip writing docs/images/tiny_grid_strokes.svg")
    args = parser.parse_args()

    (X_train, y_train), (X_test, y_test) = make_tiny_dataset()
    sample = rows_to_vec(PROTOTYPES[2])

    print("=" * 78)
    print(" FROM 2D COORDINATES TO PIXELS: Tiny 3x5 Grid Bridge (15 inputs -> 6 -> 3)")
    print("=" * 78)
    print(" 1) UNROLLING A 3x5 PICTURE INTO 15 INPUT NUMBERS (example: digit '2'):\n")
    art = ascii_3x5(sample)
    for r in range(5):
        row_nums = sample[r * 3:(r + 1) * 3]
        idx_s = f"x[{r*3:2d}..{r*3+2:2d}]"
        print(f"      |{art[r]}|   -->   {idx_s} = [{', '.join(f'{v:.0f}' for v in row_nums)}]")
    print("\n    Unrolled 15-input vector: [" + ", ".join(f"{v:.0f}" for v in sample) + "]")

    net = MatrixSoftmaxNetwork(n_inputs=15, n_hidden=6, n_classes=3, learning_rate=0.5, seed=1)
    n_params = 15 * 6 + 6 + 6 * 3 + 3
    net.train(X_train, y_train, epochs=150, batch_size=16, shuffle_seed=1)

    tr_acc = net.accuracy(X_train, y_train)
    te_acc = net.accuracy(X_test, y_test)
    print(f"\n 2) TRAINED `MatrixSoftmaxNetwork(15, 6, 3)` ({n_params} total weights):")
    print(f"    train accuracy ({len(X_train)} smudged grids) = {tr_acc:.1%}")
    print(f"    test accuracy  ({len(X_test)} unseen grids)  = {te_acc:.1%}")

    print("\n 3) RESHAPING EACH HIDDEN NEURON'S 15 WEIGHTS BACK INTO A 3x5 STROKE MAP:")
    print("    ('++' = wants ink here, '--' = hates ink here)\n")
    maps = [ascii_weight_3x5(net.w_hidden[:, j]) for j in range(6)]
    print("    " + "   ".join(f"  h{j+1}  " for j in range(6)))
    print("    " + "   ".join("+------+" for _ in range(6)))
    for r in range(5):
        print("    " + "   ".join(f"|{maps[j][r]}|" for j in range(6)))
    print("    " + "   ".join("+------+" for _ in range(6)))
    for j in range(6):
        v = net.w_out[j]
        print(f"    h{j+1} votes -> digit 0: {v[0]:+5.2f},  digit 1: {v[1]:+5.2f},  digit 2: {v[2]:+5.2f}")

    print("\n 4) COMPARE WITH LESSON 04 (MNIST):")
    print("    This script :  3 x  5 =  15 inputs ->   6 hidden ->  3 outputs (   117 weights)")
    print("    Lesson 04   : 28 x 28 = 784 inputs -> 100 hidden -> 10 outputs (79,510 weights)")
    print("    Exact same `MatrixSoftmaxNetwork` 6-line algorithm — zero new math!")

    if not args.no_svg:
        write_tiny_strokes_svg(net, te_acc, OUT_SVG)
        print(f"\n Saved {os.path.relpath(OUT_SVG, HERE)}")


if __name__ == "__main__":
    main()
