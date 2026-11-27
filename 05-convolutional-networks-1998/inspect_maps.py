"""
Looking inside a trained CNN: edges (Conv1) -> strokes & curves (Conv2) -> digit.

Loads `data/trained_cnn.npz` (produced by `train_cnn.py`), passes a real unseen
MNIST test digit through every layer, and displays:
  1. The 6 learned 5x5 Conv1 filters and their 12x12 Pool1 edge maps
  2. The 16 higher-level 4x4 Pool2 stroke/part maps
  3. The final 10 softmax probabilities

Run:
    python3 inspect_maps.py                # inspect test digit #0 (a '7')
    python3 inspect_maps.py --index 4      # inspect test digit #4 (a '4')
    python3 inspect_maps.py --no-svg       # terminal output only
"""

import argparse
from html import escape as esc
import os
import sys
import numpy as np

from cnn import TinyLeNet
from mnist_data import ascii_digit, ascii_feature_map, ascii_filter, load_mnist_images

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "data", "trained_cnn.npz")


def _svg_gray(grid, x0, y0, cell, max_val=None):
    h, w = grid.shape
    hi = float(np.max(grid)) if max_val is None else float(max_val)
    if hi <= 1e-12:
        hi = 1.0
    parts = [f'<rect class="grid-bg" x="{x0}" y="{y0}" width="{w * cell}" height="{h * cell}" rx="2"/>']
    for r in range(h):
        for c in range(w):
            v = float(np.clip(grid[r, c] / hi, 0.0, 1.0))
            if v < 0.04:
                continue
            parts.append(
                f'<rect class="ink" x="{x0 + c * cell}" y="{y0 + r * cell}" '
                f'width="{cell}" height="{cell}" fill-opacity="{v:.2f}"/>'
            )
    parts.append(f'<rect class="frame" x="{x0}" y="{y0}" width="{w * cell}" height="{h * cell}" rx="2"/>')
    return parts


def write_hierarchy_svg(img, label, test_index, fwd, out_path):
    """Save Input -> Pool1 (6 x 12x12) -> Pool2 (16 x 4x4) -> Softmax probabilities SVG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    p1 = fwd["p1"][0]      # (6, 12, 12)
    p2 = fwd["p2"][0]      # (16, 4, 4)
    probs = fwd["probs"][0]
    guess = int(np.argmax(probs))

    width, height = 880, 390
    parts = []

    # 1. Input 28x28
    ix, iy = 24, 124
    parts.append(f'<text class="col" x="{ix + 70}" y="86" text-anchor="middle">1 · Input</text>')
    parts.append(f'<text class="sub2" x="{ix + 70}" y="102" text-anchor="middle">1 × 28 × 28</text>')
    parts.extend(_svg_gray(img, ix, iy, 5, max_val=1.0))
    parts.append(f'<text class="cap" x="{ix + 70}" y="{iy + 158}" text-anchor="middle">test #{test_index} (true {label})</text>')

    # 2. Pool1: 6 maps of 12x12 arranged 2x3 (cell = 5 -> 60x60)
    p1x, p1y = 205, 114
    parts.append(f'<text class="col" x="{p1x + 68}" y="86" text-anchor="middle">2 · Conv1 + Pool1</text>')
    parts.append(f'<text class="sub2" x="{p1x + 68}" y="102" text-anchor="middle">6 × 12 × 12 (edges)</text>')
    p1_hi = float(p1.max()) or 1.0
    for f in range(6):
        row, col = divmod(f, 2)
        x = p1x + col * 72
        y = p1y + row * 82
        parts.extend(_svg_gray(p1[f], x, y, 5, max_val=p1_hi))
        parts.append(f'<text class="cap" x="{x + 30}" y="{y + 73}" text-anchor="middle">f{f + 1}</text>')

    # 3. Pool2: 16 maps of 4x4 arranged 4x4 (cell = 11 -> 44x44)
    p2x, p2y = 398, 114
    parts.append(f'<text class="col" x="{p2x + 110}" y="86" text-anchor="middle">3 · Conv2 + Pool2</text>')
    parts.append(f'<text class="sub2" x="{p2x + 110}" y="102" text-anchor="middle">16 × 4 × 4 (strokes &amp; parts)</text>')
    p2_hi = float(p2.max()) or 1.0
    for f in range(16):
        row, col = divmod(f, 4)
        x = p2x + col * 58
        y = p2y + row * 62
        parts.extend(_svg_gray(p2[f], x, y, 11, max_val=p2_hi))
        parts.append(f'<text class="cap" x="{x + 22}" y="{y + 55}" text-anchor="middle">m{f + 1}</text>')

    # 4. Softmax bars
    bx, by = 668, 116
    bar_w = 132
    parts.append(f'<text class="col" x="{bx + 90}" y="86" text-anchor="middle">4 · FC + Softmax</text>')
    parts.append(f'<text class="sub2" x="{bx + 90}" y="102" text-anchor="middle">256 → 10 probabilities</text>')
    for d in range(10):
        y = by + d * 24
        p = float(probs[d])
        cls = "bar-win" if d == guess else "bar"
        parts.append(f'<text class="cap" x="{bx}" y="{y + 12}">{d}</text>')
        parts.append(f'<rect class="bar-bg" x="{bx + 18}" y="{y + 1}" width="{bar_w}" height="14" rx="3"/>')
        parts.append(f'<rect class="{cls}" x="{bx + 18}" y="{y + 1}" width="{max(1.5, p * bar_w):.1f}" height="14" rx="3"/>')
        parts.append(f'<text class="cap" x="{bx + 18 + bar_w + 6}" y="{y + 12}">{p * 100:5.1f}%</text>')

    # Connecting arrows between stages
    for ax1, ax2 in ((170, 196), (348, 388), (632, 658)):
        parts.append(f'<line class="arrow" x1="{ax1}" y1="220" x2="{ax2}" y2="220"/>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="CNN feature hierarchy from input digit through Pool1 and Pool2 to softmax probabilities">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #dddcd6;
    --ink: #0b0b0b; --muted: #52514e; --pos: #2a78d6; --good: #1baf7a;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #353532;
      --ink: #f0efec; --muted: #c3c2b7; --pos: #3987e5; --good: #199e70;
    }}
  }}
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .col {{ font-size: 13px; font-weight: 700; fill: var(--ink); }}
  .sub2 {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .cap {{ font-size: 10.5px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grid-bg {{ fill: var(--canvas); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .ink {{ fill: var(--ink); }}
  .bar-bg {{ fill: var(--canvas); stroke: var(--border); stroke-width: 1; }}
  .bar {{ fill: var(--pos); fill-opacity: 0.5; }}
  .bar-win {{ fill: var(--good); }}
  .arrow {{ stroke: var(--border); stroke-width: 2; }}
</style>
<text class="title" x="24" y="28">{esc("Hierarchical vision inside TinyLeNet: pixels → edges → strokes & parts → digit")}</text>
<text class="sub" x="24" y="48">{esc(f"Test digit #{test_index} (true {label}) → predicted {guess} ({probs[guess] * 100:.2f}% confidence). Each stage compresses space while deepening features.")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, default=0, help="MNIST test image index (default: 0, a '7')")
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/feature_hierarchy.svg")
    args = parser.parse_args()

    if not os.path.isfile(MODEL_PATH):
        print(f"No trained CNN found at {MODEL_PATH}.\nRun `python3 train_cnn.py` first.", file=sys.stderr)
        sys.exit(1)

    net = TinyLeNet.load(MODEL_PATH)
    _, (X_test, y_test) = load_mnist_images()
    idx = max(0, min(len(X_test) - 1, args.index))
    img = X_test[idx, 0]
    label = int(y_test[idx])

    fwd = net.forward_with_maps(X_test[idx])
    p1 = fwd["p1"][0]
    p2 = fwd["p2"][0]
    probs = fwd["probs"][0]
    guess = int(np.argmax(probs))

    print("=" * 74)
    print(f" Inside TinyLeNet on MNIST test #{idx} (true = {label}, predicted = {guess} at {probs[guess]:.2%})")
    print("=" * 74)
    print(ascii_digit(img, indent="    ", wide=True, crop=2))

    print("\n Layer 1 — Conv1 (6 learned 5x5 filters) -> ReLU -> MaxPool1 (6 x 12x12):")
    for f in range(net.c1):
        print(f"\n   Filter {f + 1} (max Pool1 activation = {p1[f].max():.2f}):")
        k_lines = ascii_filter(net.conv1_w[f, 0])
        m_lines = ascii_feature_map(p1[f], wide=True)
        for r in range(len(m_lines)):
            left = k_lines[r] if r < len(k_lines) else " " * len(k_lines[0])
            print(f"     {left}    |{m_lines[r]}|")

    # Top 4 most-active Conv2/Pool2 maps
    p2_peaks = np.max(p2, axis=(1, 2))
    top_m = np.argsort(-p2_peaks)[:4]
    print("\n Layer 2 — Top 4 most-active Pool2 maps (out of 16 maps of 4x4):")
    for m in top_m:
        print(f"\n   Map m{m + 1} (peak = {p2_peaks[m]:.2f}):")
        for line in ascii_feature_map(p2[m], wide=True):
            print("     |" + line + "|")

    print("\n Output — Softmax probabilities:")
    for d in range(10):
        bar = "#" * int(round(probs[d] * 30))
        mark = "  <-- predicted" if d == guess else ""
        print(f"   digit {d}: {probs[d] * 100:6.2f}%  {bar}{mark}")

    if not args.no_svg:
        out_path = os.path.join(HERE, "docs", "images", "feature_hierarchy.svg")
        write_hierarchy_svg(img, label, idx, fwd, out_path)
        print(f"\n  Saved figure -> {os.path.relpath(out_path, HERE)}")


if __name__ == "__main__":
    main()
