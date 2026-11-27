"""
Why hidden layers still matter in multi-class problems: Three Concentric Zones.

On Iris petals, the three species sit mostly side-by-side (`setosa` -> `versicolor`
-> `virginica`), so even a linear 3-class model does fairly well.

What if class 0 ("core") sits inside class 1 ("ring"), which sits inside class 2
("outer") — a 3-class bullseye?
  * `LinearSoftmax` (no hidden layer) can only slice the plane into straight
    pie wedges and scores around ~40-50%.
  * `SoftmaxNetwork` (hidden layer) arranges its hidden lines around both
    rings and carves out all three curved territories (~95%+).

Run:
    python3 train_zones.py
    python3 train_zones.py --hidden 4     # fewer lines -> rougher polygon rings
"""

import argparse
from html import escape as esc
import os
import random

from softmax_mlp import LinearSoftmax, SoftmaxNetwork, ascii_territory_map, confusion_matrix, load_csv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "three_zones.csv")
IMAGES_DIR = os.path.join(HERE, "docs", "images")
ZONES = ["core", "ring", "outer"]
CHARS = ("C", "R", "O")


def load_zones(split_seed=42):
    rows = load_csv(DATA_PATH)
    X = [[float(r["x"]), float(r["y"])] for r in rows]
    y = [int(r["zone"]) for r in rows]
    rng = random.Random(split_seed)
    idx = list(range(len(X)))
    rng.shuffle(idx)
    cut = int(len(idx) * 0.8)  # 192 train, 48 test
    tr, te = idx[:cut], idx[cut:]
    return [X[i] for i in tr], [y[i] for i in tr], [X[i] for i in te], [y[i] for i in te]


def write_zones_svg(lin, net, X_all, y_all, lin_acc, net_acc, out_path):
    """Side-by-side SVG: Linear 3-wedge failure vs Hidden-layer 3-ring bullseye."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 720, 390
    tile_size = 280
    top = 74
    left_a, left_b = 48, 392

    def render_panel(ox, model, subtitle, draw_hidden_lines=False):
        n = 56
        cell = tile_size / n
        parts = [f'<text class="ptitle" x="{ox + tile_size / 2:.1f}" y="{top - 10}" text-anchor="middle">{esc(subtitle)}</text>']
        parts.append(f'<rect x="{ox}" y="{top}" width="{tile_size}" height="{tile_size}" fill="var(--canvas)"/>')

        for r in range(n):
            py = 1.0 - (r + 0.5) / n * 2.0
            run_cls, run_op, run_start = None, None, 0
            for c in range(n + 1):
                if c < n:
                    px = -1.0 + (c + 0.5) / n * 2.0
                    _, probs = model.forward([px, py])
                    win = max(range(3), key=lambda k: probs[k])
                    op = round(0.08 + 0.25 * max(0.0, (probs[win] - 1.0 / 3.0) / (2.0 / 3.0)), 2)
                else:
                    win, op = -1, -1.0
                if (win, op) != (run_cls, run_op):
                    if run_cls is not None:
                        span = c - run_start
                        parts.append(
                            f'<rect class="c{run_cls}" x="{ox + run_start * cell:.1f}" y="{top + r * cell:.1f}" '
                            f'width="{span * cell + 0.5:.1f}" height="{cell + 0.5:.1f}" fill-opacity="{run_op:.2f}"/>'
                        )
                    run_cls, run_op, run_start = win, op, c

        def sx(x):
            return ox + (x + 1.0) / 2.0 * tile_size

        def sy(y):
            return top + (1.0 - y) / 2.0 * tile_size

        # True ring guides
        for rad in (0.42, 0.78):
            parts.append(
                f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" r="{rad / 2.0 * tile_size:.1f}" '
                f'fill="none" stroke="var(--ink)" stroke-opacity="0.25" stroke-dasharray="3 3"/>'
            )

        if draw_hidden_lines:
            for w, b in zip(model.w_hidden, model.b_hidden):
                pts = []
                if abs(w[1]) > 1e-9:
                    for xv in (-1.0, 1.0):
                        yv = -(w[0] * xv + b) / w[1]
                        if -1.0 <= yv <= 1.0:
                            pts.append((xv, yv))
                if abs(w[0]) > 1e-9:
                    for yv in (-1.0, 1.0):
                        xv = -(w[1] * yv + b) / w[0]
                        if -1.0 <= xv <= 1.0:
                            pts.append((xv, yv))
                if len(pts) >= 2:
                    (ax, ay), (bx, by) = pts[0], pts[1]
                    parts.append(
                        f'<line class="hline" x1="{sx(ax):.1f}" y1="{sy(ay):.1f}" '
                        f'x2="{sx(bx):.1f}" y2="{sy(by):.1f}"/>'
                    )

        for (px, py), cls in zip(X_all, y_all):
            cx, cy = sx(px), sy(py)
            if cls == 0:
                parts.append(f'<circle class="pt c0" cx="{cx:.1f}" cy="{cy:.1f}" r="3.2"/>')
            elif cls == 1:
                parts.append(
                    f'<polygon class="pt c1" points="{cx:.1f},{cy - 3.8:.1f} '
                    f'{cx - 3.5:.1f},{cy + 2.9:.1f} {cx + 3.5:.1f},{cy + 2.9:.1f}"/>'
                )
            else:
                parts.append(
                    f'<polygon class="pt c2" points="{cx:.1f},{cy - 3.8:.1f} {cx + 3.8:.1f},{cy:.1f} '
                    f'{cx:.1f},{cy + 3.8:.1f} {cx - 3.8:.1f},{cy:.1f}"/>'
                )

        parts.append(f'<rect class="frame" x="{ox}" y="{top}" width="{tile_size}" height="{tile_size}"/>')
        return "\n".join(parts)

    panel_a = render_panel(left_a, lin, f"No hidden layer (2 → 3): {lin_acc:.1%} test", False)
    panel_b = render_panel(left_b, net, f"8 hidden neurons (2 → 8 → 3): {net_acc:.1%} test", True)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Comparison of linear wedges versus multi-layer bullseye territories on three concentric zones">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #d5d4ce;
    --ink: #0b0b0b; --muted: #52514e;
    --k0: #2a78d6; --k1: #eb6834; --k2: #1baf7a;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #3a3a36;
      --ink: #f0efec; --muted: #c3c2b7;
      --k0: #3987e5; --k1: #f07b4c; --k2: #2cc990;
    }}
  }}
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .ptitle {{ font-size: 13px; font-weight: 600; fill: var(--ink); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .hline {{ stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 4; stroke-opacity: 0.55; }}
  .c0 {{ fill: var(--k0); }} .c1 {{ fill: var(--k1); }} .c2 {{ fill: var(--k2); }}
  .pt {{ stroke: var(--surface); stroke-width: 1.0; }}
</style>
<text class="title" x="{left_a}" y="27">{esc("Three concentric zones: straight wedges vs. hidden-layer rings")}</text>
<text class="sub" x="{left_a}" y="46">{esc("● core (r < 0.42)   ▲ ring (0.42..0.78)   ◆ outer (r ≥ 0.78)   ·   dotted circles = true zone boundaries")}</text>
{panel_a}
{panel_b}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, default=8, help="hidden neurons for the multi-layer network")
    parser.add_argument("--lr", type=float, default=0.8, help="learning rate")
    parser.add_argument("--epochs", type=int, default=600, help="training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="mini-batch size")
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    parser.add_argument("--no-svg", action="store_true", help="skip writing docs/images/zones_territories.svg")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_zones()

    print("=" * 76)
    print(" THREE CONCENTRIC ZONES: Why Linear Softmax Needs Hidden Layers")
    print("=" * 76)
    print(f" Dataset : {len(X_train)} training points, {len(X_test)} test points across core / ring / outer")

    lin = LinearSoftmax(2, 3, learning_rate=0.5, seed=args.seed)
    lin.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size, shuffle_seed=args.seed)
    lin_te = lin.accuracy(X_test, y_test)
    print(f"\n Part A — Linear softmax (2 -> 3, no hidden layer):")
    print(f"   train accuracy = {lin.accuracy(X_train, y_train):.1%}   test accuracy = {lin_te:.1%}")
    print("   (Linear softmax can only slice straight wedges through the plane!)")

    net = SoftmaxNetwork(2, args.hidden, 3, learning_rate=args.lr, seed=args.seed)
    net.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size, shuffle_seed=args.seed)
    net_tr = net.accuracy(X_train, y_train)
    net_te = net.accuracy(X_test, y_test)
    print(f"\n Part B — Multi-layer softmax (2 -> {args.hidden} -> 3):")
    print(f"   train accuracy = {net_tr:.1%}   test accuracy = {net_te:.1%}")

    cm = confusion_matrix(y_test, [net.predict(x) for x in X_test], 3)
    print("\n Confusion matrix on 48 unseen test points:")
    for r, name in enumerate(ZONES):
        print(f"   true {name:<6} | " + "  ".join(f"{cm[r][c]:3d}" for c in range(3)))

    print("\n Learned 2D bullseye territory map (C = core '.', R = ring ':', O = outer ' '):")
    print(ascii_territory_map(net.predict, X_train + X_test, y_train + y_test,
                              (-1.0, 1.0), (-1.0, 1.0), point_chars=CHARS))

    if not args.no_svg and args.hidden == 8 and args.seed == 1:
        out = os.path.join(IMAGES_DIR, "zones_territories.svg")
        write_zones_svg(lin, net, X_train + X_test, y_train + y_test, lin_te, net_te, out)
        print(f"\n Saved {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()
