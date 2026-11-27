"""
Experiment 1 (No learning yet): Hand-designed 5x5 convolution filters.

Before training a single weight, see what convolution + ReLU + 2x2 max-pooling
actually DO to a real handwritten digit. We define four classic 5x5 edge/stroke
detectors:

  1. Vertical edge   (left dark -> right ink)
  2. Horizontal edge (top dark -> bottom ink)
  3. Diagonal '/'    (bottom-left to top-right stroke)
  4. Diagonal '\\'    (top-left to bottom-right stroke)

Sliding each 5x5 filter across a 28x28 digit produces a 24x24 feature map that
lights up wherever that edge appears, regardless of where it sits in the frame.

Run:
    python3 hand_filters.py                # inspect MNIST test digit #4 (a '4')
    python3 hand_filters.py --index 0      # try test digit #0 (a '7')
    python3 hand_filters.py --no-svg       # terminal only
"""

import argparse
from html import escape as esc
import os
import numpy as np

from cnn import HAND_FILTERS, conv2d_forward, maxpool2d_forward, relu
from mnist_data import ascii_digit, ascii_feature_map, ascii_filter, load_mnist_images

HERE = os.path.dirname(os.path.abspath(__file__))


def apply_hand_filters(image_28):
    """Run all 4 hand-designed 5x5 filters -> ReLU -> 2x2 MaxPool on one image."""
    X = np.asarray(image_28, dtype=np.float64).reshape(1, 1, 28, 28)
    W = np.array([f["kernel"] for f in HAND_FILTERS], dtype=np.float64)[:, None, :, :]
    b = np.zeros(len(HAND_FILTERS), dtype=np.float64)
    z, _ = conv2d_forward(X, W, b)
    a = relu(z)
    p, _ = maxpool2d_forward(a)
    return z[0], a[0], p[0]


def _svg_grayscale_grid(grid, x0, y0, cell, max_val=None):
    """Render a non-negative 2D array as SVG ink rects over a canvas rect."""
    h, w = grid.shape
    hi = float(np.max(grid)) if max_val is None else float(max_val)
    if hi <= 1e-12:
        hi = 1.0
    parts = [
        f'<rect class="grid-bg" x="{x0}" y="{y0}" width="{w * cell}" height="{h * cell}" rx="3"/>'
    ]
    for r in range(h):
        for c in range(w):
            v = float(np.clip(grid[r, c] / hi, 0.0, 1.0))
            if v < 0.03:
                continue
            parts.append(
                f'<rect class="ink" x="{x0 + c * cell}" y="{y0 + r * cell}" '
                f'width="{cell}" height="{cell}" fill-opacity="{v:.2f}"/>'
            )
    parts.append(
        f'<rect class="frame" x="{x0}" y="{y0}" width="{w * cell}" height="{h * cell}" rx="3"/>'
    )
    return parts


def _svg_signed_grid(grid, x0, y0, cell):
    """Render a signed 2D filter (blue = positive, red = negative)."""
    h, w = grid.shape
    scale = float(np.max(np.abs(grid))) or 1.0
    parts = [
        f'<rect class="grid-bg" x="{x0}" y="{y0}" width="{w * cell}" height="{h * cell}" rx="3"/>'
    ]
    for r in range(h):
        for c in range(w):
            v = float(grid[r, c]) / scale
            if abs(v) < 0.03:
                continue
            cls = "pos" if v > 0 else "neg"
            op = min(1.0, abs(v) * 0.92)
            parts.append(
                f'<rect class="{cls}" x="{x0 + c * cell}" y="{y0 + r * cell}" '
                f'width="{cell}" height="{cell}" fill-opacity="{op:.2f}"/>'
            )
    parts.append(
        f'<rect class="frame" x="{x0}" y="{y0}" width="{w * cell}" height="{h * cell}" rx="3"/>'
    )
    return parts


def write_hand_filters_svg(image_28, label, test_index, relu_maps, pool_maps, out_path):
    """Save Input -> 4 Hand-designed 5x5 Filters -> ReLU (24x24) -> MaxPool (12x12) SVG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    width, height = 840, 560
    parts = []

    # Input digit on the left, vertically centered
    in_cell = 5
    in_x, in_y = 28, 196
    parts.append(f'<text class="col-hdr" x="{in_x + 14 * in_cell}" y="{in_y - 12}" text-anchor="middle">Input digit ({label})</text>')
    parts.extend(_svg_grayscale_grid(image_28, in_x, in_y, in_cell, max_val=1.0))
    parts.append(f'<text class="cap" x="{in_x + 14 * in_cell}" y="{in_y + 28 * in_cell + 18}" text-anchor="middle">28 × 28 (test #{test_index})</text>')

    # Column headers for the 4 filters
    k_x = 240
    m_x = 435
    p_x = 665
    parts.append(f'<text class="col-hdr" x="{k_x + 40}" y="82" text-anchor="middle">5 × 5 filter</text>')
    parts.append(f'<text class="col-hdr" x="{m_x + 48}" y="82" text-anchor="middle">Conv + ReLU (24 × 24)</text>')
    parts.append(f'<text class="col-hdr" x="{p_x + 48}" y="82" text-anchor="middle">MaxPool 2×2 (12 × 12)</text>')

    row_y0 = 102
    row_step = 112

    for i, f in enumerate(HAND_FILTERS):
        ry = row_y0 + i * row_step
        kernel = np.array(f["kernel"], dtype=np.float64)

        # Arrow from input to kernel
        parts.append(
            f'<path class="arrow" d="M {in_x + 28 * in_cell + 10} {in_y + 70} '
            f'C {in_x + 28 * in_cell + 40} {in_y + 70}, {k_x - 36} {ry + 40}, {k_x - 8} {ry + 40}"/>'
        )

        # 5x5 filter (cell = 16 -> 80x80)
        parts.extend(_svg_signed_grid(kernel, k_x, ry, 16))
        parts.append(f'<text class="lbl" x="{k_x + 40}" y="{ry + 96}" text-anchor="middle">{esc(f["name"])}</text>')

        # Arrow kernel -> feature map
        parts.append(f'<line class="arrow" x1="{k_x + 92}" y1="{ry + 40}" x2="{m_x - 14}" y2="{ry + 40}"/>')

        # 24x24 ReLU feature map (cell = 4 -> 96x96)
        parts.extend(_svg_grayscale_grid(relu_maps[i], m_x, ry - 8, 4))
        parts.append(f'<text class="cap" x="{m_x + 48}" y="{ry + 101}" text-anchor="middle">max {relu_maps[i].max():.2f}</text>')

        # Arrow feature map -> maxpool
        parts.append(f'<line class="arrow" x1="{m_x + 110}" y1="{ry + 40}" x2="{p_x - 14}" y2="{ry + 40}"/>')

        # 12x12 MaxPool map (cell = 8 -> 96x96)
        parts.extend(_svg_grayscale_grid(pool_maps[i], p_x, ry - 8, 8))
        parts.append(f'<text class="cap" x="{p_x + 48}" y="{ry + 101}" text-anchor="middle">144 values (¼ size)</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Hand-designed 5x5 convolution filters applied to a handwritten digit">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #dddcd6;
    --ink: #0b0b0b; --muted: #52514e; --pos: #2a78d6; --neg: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #353532;
      --ink: #f0efec; --muted: #c3c2b7; --pos: #3987e5; --neg: #e66767;
    }}
  }}
  .title {{ font-size: 16.5px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .col-hdr {{ font-size: 12.5px; font-weight: 700; fill: var(--ink); }}
  .lbl {{ font-size: 12px; font-weight: 600; fill: var(--ink); }}
  .cap {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grid-bg {{ fill: var(--canvas); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .ink {{ fill: var(--ink); }}
  .pos {{ fill: var(--pos); }}
  .neg {{ fill: var(--neg); }}
  .arrow {{ fill: none; stroke: var(--border); stroke-width: 1.5; }}
</style>
<text class="title" x="28" y="30">{esc("Hand-designed 5 × 5 filters: seeing edges before any learning")}</text>
<text class="sub" x="28" y="50">{esc("Blue = positive weight · Red = negative weight · Each filter slides across every 5 × 5 patch of the same digit.")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, default=4, help="MNIST test digit index (default: 4, a crisp '4')")
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/hand_filters.svg")
    args = parser.parse_args()

    _, (X_test, y_test) = load_mnist_images()
    idx = max(0, min(len(X_test) - 1, args.index))
    img = X_test[idx, 0]
    label = int(y_test[idx])

    z_maps, relu_maps, pool_maps = apply_hand_filters(img)

    print("=" * 74)
    print(f" Hand-Designed 5x5 Filters on MNIST test digit #{idx} (true label = {label})")
    print("=" * 74)
    print(ascii_digit(img, indent="    ", wide=True, crop=2))

    for i, f in enumerate(HAND_FILTERS):
        print(f"\n--- Filter {i + 1}: {f['name']} ---")
        print(f"    {f['description']}")
        print("    5x5 weights ('##' strong +, '++' mild +, '..' 0, '--' mild -, '==' strong -):")
        for line in ascii_filter(f["kernel"]):
            print("      " + line)
        pos_pct = float(np.mean(z_maps[i] > 0) * 100.0)
        print(f"    Raw conv range: [{z_maps[i].min():+.2f}, {z_maps[i].max():+.2f}] · "
              f"{pos_pct:.1f}% positive (kept by ReLU)")
        print("    12x12 MaxPool feature map (shrunk 2x2 from the 24x24 ReLU map):")
        for line in ascii_feature_map(pool_maps[i], wide=True):
            print("      |" + line + "|")

    if not args.no_svg:
        out_path = os.path.join(HERE, "docs", "images", "hand_filters.svg")
        write_hand_filters_svg(img, label, idx, relu_maps, pool_maps, out_path)
        print(f"\n  Saved figure -> {os.path.relpath(out_path, HERE)}")


if __name__ == "__main__":
    main()
