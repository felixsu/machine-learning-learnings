"""
Teach a multi-layer network to classify ALL THREE Iris flower species (1936/1989).

Lesson 01 had to leave out Fisher's third species (*virginica*) because a single
perceptron only answers yes/no (`0` or `1`). Here we bring all 150 flowers back:
  0 = setosa       (S)
  1 = versicolor   (V)
  2 = virginica    (G)

Plain Python only — zero libraries needed!

Run:
    python3 train_iris.py                   # 2 petal features, linear vs hidden network
    python3 train_iris.py --trace           # every number in mini-batch #1 + slope check
    python3 train_iris.py --all-features    # all 4 flower measurements (leaves 2D plots behind!)
    python3 train_iris.py --compare-losses  # watch sigmoid+MSE stall vs softmax+cross-entropy
"""

import argparse
from html import escape as esc
import math
import os
import random

from softmax_mlp import (
    LinearSoftmax,
    SoftmaxNetwork,
    ascii_territory_map,
    confusion_matrix,
    cross_entropy_loss,
    load_csv,
    one_hot_row,
    softmax,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "iris_all_three.csv")
IMAGES_DIR = os.path.join(HERE, "docs", "images")

ALL_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES = ["setosa", "versicolor", "virginica"]
SPECIES_TO_ID = {name: i for i, name in enumerate(SPECIES)}
CHARS = ("S", "V", "G")


def load_iris_split(features, split_seed=42):
    rows = load_csv(DATA_PATH)
    X = [[float(r[f]) for f in features] for r in rows]
    y = [SPECIES_TO_ID[r["species"]] for r in rows]

    rng = random.Random(split_seed)
    idx = list(range(len(X)))
    rng.shuffle(idx)
    cut = int(len(idx) * 0.8)  # 120 train, 30 unseen test flowers
    train_idx, test_idx = idx[:cut], idx[cut:]
    return (
        [X[i] for i in train_idx],
        [y[i] for i in train_idx],
        [X[i] for i in test_idx],
        [y[i] for i in test_idx],
        train_idx,
    )


def print_confusion(cm, title="Confusion matrix on 30 unseen test flowers"):
    print(f"\n {title} (row = true species, col = predicted):")
    header = "                  " + "".join(f"pred {s[:6]:<7}" for s in SPECIES)
    print(header)
    print("   " + "-" * (len(header) - 3))
    for r, name in enumerate(SPECIES):
        cells = "".join(f"{cm[r][c]:>8d}    " for c in range(len(SPECIES)))
        print(f"   true {name:<10} |{cells}")


def print_trace(features, hidden, lr, batch_size, seed, X_train, y_train, orig_indices):
    """Print every number of mini-batch #1 and verify `prob - target` numerically."""
    net = SoftmaxNetwork(len(features), hidden, 3, learning_rate=lr, seed=seed)
    order = list(range(len(X_train)))
    random.Random(seed).shuffle(order)
    batch_ids = order[:batch_size]
    Xb = [X_train[k] for k in batch_ids]
    yb = [y_train[k] for k in batch_ids]

    x0, y0 = Xb[0], yb[0]
    csv_row = orig_indices[batch_ids[0]] + 1
    z_h, h0, z_out, probs = net.forward_with_sums(x0)
    loss0 = cross_entropy_loss(probs, y0)
    t_vec = one_hot_row(y0, 3)

    print("\n" + "=" * 76)
    print(f" TRACE: mini-batch #1 ({batch_size} flowers), inspecting flower #{csv_row} ({SPECIES[y0]})")
    print("=" * 76)
    feat_str = ", ".join(f"{f}={v:.1f} cm" for f, v in zip(features, x0))
    print(f" 1) INPUT ({len(features)} numbers): {feat_str}")
    print(f"    Starting weights scaled by 1/sqrt({len(features)}) = {1.0 / math.sqrt(len(features)):.4f}")

    print(f"\n 2) HIDDEN LAYER ({hidden} sigmoid neurons):")
    print("    z_hidden = [" + ", ".join(f"{v:+.4f}" for v in z_h) + "]")
    print("    hidden   = [" + ", ".join(f"{v:.4f}" for v in h0) + "]")

    m = max(z_out)
    exps = [math.exp(z - m) for z in z_out]
    exp_sum = sum(exps)
    print(f"\n 3) THREE OUTPUT SCORES -> SOFTMAX PROBABILITIES (max_z = {m:+.4f}, sum exp = {exp_sum:.4f}):")
    print("    Class          Raw score z[c]   exp(z[c]-max)   Probability p[c]   Target")
    print("    -------------------------------------------------------------------------")
    for c, name in enumerate(SPECIES):
        mark = " <-- true" if c == y0 else ""
        print(f"    {c}: {name:<10}    {z_out[c]:+10.4f}      {exps[c]:10.4f}       {probs[c]:7.4f} ({probs[c]*100:5.1f}%)      {int(t_vec[c])}{mark}")
    print(f"    Total                        {exp_sum:10.4f}       {sum(probs):7.4f} (100.0%)")

    print(f"\n 4) CROSS-ENTROPY LOSS on this flower:")
    print(f"    loss = -log(prob[{y0}]) = -log({probs[y0]:.4f}) = {loss0:.4f}")

    print("\n 5) WHY OUTPUT BLAME IS SIMPLY (prob - target) — VERIFIED WITHOUT CALCULUS:")
    eps = 1e-6
    print("    Nudge each raw score z[c] by +0.000001 and measure how much loss changes:")
    print("    Class          Measured slope dLoss/dz[c]   Formula (prob[c] - target[c])")
    print("    -------------------------------------------------------------------------")
    for c, name in enumerate(SPECIES):
        nudged = list(z_out)
        nudged[c] += eps
        nudged_loss = cross_entropy_loss(softmax(nudged), y0)
        measured_slope = (nudged_loss - loss0) / eps
        formula_blame = probs[c] - t_vec[c]
        print(f"    {c}: {name:<10}         {measured_slope:+14.6f}                {formula_blame:+14.6f}")

    batch_loss_before = net.loss(Xb, yb)
    info = net.train_batch(Xb, yb)
    batch_loss_after = net.loss(Xb, yb)
    _, probs_after = net.forward(x0)

    print(f"\n 6) MINI-BATCH AVERAGING across all {batch_size} flowers in batch #1:")
    print("    First 3 flowers' individual (prob - target) blame vectors:")
    for idx in range(min(3, len(Xb))):
        d_vec = info["delta_out_list"][idx]
        print(f"      flower {idx + 1} (true={SPECIES[yb[idx]]:<10}): [" + ", ".join(f"{v:+.4f}" for v in d_vec) + "]")
    print("    Averaged delta_out across all "
          f"{batch_size} flowers: [" + ", ".join(f"{v:+.4f}" for v in info["avg_delta_out"]) + "]")
    print(f"    Mini-batch #1 average loss: {batch_loss_before:.4f}  -->  {batch_loss_after:.4f} (after 1 weight update)")
    print(f"    Flower #{csv_row} true-class probability: {probs[y0]:.4f}  -->  {probs_after[y0]:.4f}")


def run_loss_comparison(X_train, y_train, X_test, y_test, hidden=6, lr=0.25, epochs=120, batch_size=16, seed=1):
    """Compare Softmax + Cross-Entropy vs Sigmoid + Squared Error from a confident-wrong start."""
    ce_net = SoftmaxNetwork(len(X_train[0]), hidden, 3, learning_rate=lr, seed=seed, loss_mode="cross_entropy")
    mse_net = SoftmaxNetwork(len(X_train[0]), hidden, 3, learning_rate=lr, seed=seed, loss_mode="mse")

    # Start both networks confidently wrong: strongly favouring setosa (+4.5) and
    # strongly rejecting versicolor (-4.5) and virginica (-4.5).
    for net in (ce_net, mse_net):
        net.b_out = [4.5, -4.5, -4.5]

    ce_acc = [ce_net.accuracy(X_test, y_test)]
    mse_acc = [mse_net.accuracy(X_test, y_test)]

    def make_hook(acc_list):
        def hook(_ep, _loss, m):
            acc_list.append(m.accuracy(X_test, y_test))
        return hook

    ce_net.train(X_train, y_train, epochs=epochs, batch_size=batch_size,
                 shuffle_seed=seed, on_epoch=make_hook(ce_acc))
    mse_net.train(X_train, y_train, epochs=epochs, batch_size=batch_size,
                  shuffle_seed=seed, on_epoch=make_hook(mse_acc))
    return ce_acc, mse_acc


def write_iris_svg(net, X_train, y_train, X_test, y_test, fx, fy, test_acc, out_path):
    """Render 2D 3-class Iris probability territories + hidden neuron lines as SVG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 680, 430
    pad_l, pad_r, pad_t, pad_b = 58, 24, 72, 54
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    x0, x1 = 0.7, 7.2
    y0, y1 = -0.1, 2.7

    def sx(x):
        return pad_l + (x - x0) / (x1 - x0) * pw

    def sy(y):
        return pad_t + (y1 - y) / (y1 - y0) * ph

    nx, ny = 64, 40
    cw, ch = pw / nx, ph / ny
    tiles = []
    for r in range(ny):
        py = y1 - (r + 0.5) / ny * (y1 - y0)
        run_cls, run_op, run_start = None, None, 0
        for c in range(nx + 1):
            if c < nx:
                px = x0 + (c + 0.5) / nx * (x1 - x0)
                _, probs = net.forward([px, py])
                win = max(range(3), key=lambda k: probs[k])
                op = round(0.08 + 0.24 * max(0.0, (probs[win] - 1.0 / 3.0) / (2.0 / 3.0)), 2)
            else:
                win, op = -1, -1.0
            if (win, op) != (run_cls, run_op):
                if run_cls is not None:
                    span = c - run_start
                    tiles.append(
                        f'<rect class="c{run_cls}" x="{pad_l + run_start * cw:.1f}" y="{pad_t + r * ch:.1f}" '
                        f'width="{span * cw + 0.5:.1f}" height="{ch + 0.5:.1f}" fill-opacity="{run_op:.2f}"/>'
                    )
                run_cls, run_op, run_start = win, op, c

    hlines = []
    for w, b in zip(net.w_hidden, net.b_hidden):
        pts = []
        if abs(w[1]) > 1e-9:
            for x in (x0, x1):
                yv = -(w[0] * x + b) / w[1]
                if y0 <= yv <= y1:
                    pts.append((x, yv))
        if abs(w[0]) > 1e-9:
            for yv in (y0, y1):
                xv = -(w[1] * yv + b) / w[0]
                if x0 <= xv <= x1:
                    pts.append((xv, yv))
        if len(pts) >= 2:
            (ax, ay), (bx, by) = pts[0], pts[1]
            hlines.append(
                f'<line class="hline" x1="{sx(ax):.1f}" y1="{sy(ay):.1f}" '
                f'x2="{sx(bx):.1f}" y2="{sy(by):.1f}"/>'
            )

    markers = []
    for split_name, X_part, y_part in (("train", X_train, y_train), ("test", X_test, y_test)):
        is_test = split_name == "test"
        for (px, py), cls in zip(X_part, y_part):
            cx, cy = sx(px), sy(py)
            extra = ' stroke-dasharray="2 1.5"' if is_test else ""
            if cls == 0:
                markers.append(f'<circle class="pt c0" cx="{cx:.1f}" cy="{cy:.1f}" r="4.3"{extra}/>')
            elif cls == 1:
                markers.append(
                    f'<polygon class="pt c1" points="{cx:.1f},{cy - 5.0:.1f} '
                    f'{cx - 4.6:.1f},{cy + 3.8:.1f} {cx + 4.6:.1f},{cy + 3.8:.1f}"{extra}/>'
                )
            else:
                markers.append(
                    f'<polygon class="pt c2" points="{cx:.1f},{cy - 5.0:.1f} {cx + 4.8:.1f},{cy:.1f} '
                    f'{cx:.1f},{cy + 5.0:.1f} {cx - 4.8:.1f},{cy:.1f}"{extra}/>'
                )

    axes = []
    for xv in range(1, 8):
        tx = sx(xv)
        axes.append(f'<line class="tick" x1="{tx:.1f}" y1="{pad_t + ph}" x2="{tx:.1f}" y2="{pad_t + ph + 5}"/>')
        axes.append(f'<text class="ax" x="{tx:.1f}" y="{pad_t + ph + 19}" text-anchor="middle">{xv}</text>')
    for yv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        ty = sy(yv)
        axes.append(f'<line class="tick" x1="{pad_l - 5}" y1="{ty:.1f}" x2="{pad_l}" y2="{ty:.1f}"/>')
        axes.append(f'<text class="ax" x="{pad_l - 9}" y="{ty + 4:.1f}" text-anchor="end">{yv:.1f}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Three Iris species territories learned by a 2-6-3 softmax network">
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
  .ax {{ font-size: 11.5px; fill: var(--muted); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .tick {{ stroke: var(--border); stroke-width: 1; }}
  .hline {{ stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 4; stroke-opacity: 0.55; }}
  .c0 {{ fill: var(--k0); }} .c1 {{ fill: var(--k1); }} .c2 {{ fill: var(--k2); }}
  .pt {{ stroke: var(--surface); stroke-width: 1.3; }}
</style>
<text class="title" x="{pad_l}" y="27">{esc(f"All three Iris species learned at once (2 → 6 → 3 softmax, test accuracy {test_acc:.1%})")}</text>
<text class="sub" x="{pad_l}" y="47">{esc("● setosa (blue)   ▲ versicolor (orange)   ◆ virginica (green)   ·   dashed lines = hidden neurons (z = 0)")}</text>
<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="var(--canvas)"/>
{chr(10).join(tiles)}
{chr(10).join(hlines)}
<rect class="frame" x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}"/>
{chr(10).join(axes)}
{chr(10).join(markers)}
<text class="ax" x="{pad_l + pw / 2:.1f}" y="{H - 12}" text-anchor="middle">{esc(f"{fx} (cm)")}</text>
<text class="ax" transform="translate(16,{pad_t + ph / 2:.1f}) rotate(-90)" text-anchor="middle">{esc(f"{fy} (cm)")}</text>
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def write_loss_comparison_svg(ce_acc, mse_acc, out_path):
    """Plot test accuracy vs epoch when starting confidently wrong: Softmax+CE vs Sigmoid+MSE."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 680, 320
    pad_l, pad_r, pad_t, pad_b = 58, 28, 68, 48
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    epochs = len(ce_acc) - 1

    def sx(ep):
        return pad_l + (ep / max(1, epochs)) * pw

    def sy(acc):
        return pad_t + (1.0 - acc) * ph

    ce_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ce_acc))
    mse_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(mse_acc))

    grids = []
    for pct_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = sy(pct_val)
        grids.append(f'<line class="grid" x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}"/>')
        grids.append(f'<text class="ax" x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end">{int(pct_val * 100)}%</text>')
    for ep in range(0, epochs + 1, 20):
        gx = sx(ep)
        grids.append(f'<text class="ax" x="{gx:.1f}" y="{pad_t + ph + 18}" text-anchor="middle">{ep}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Softmax cross-entropy recovers quickly from confident wrong weights while sigmoid squared error stalls">
<style>
  svg {{
    --surface: #fcfcfb; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --ce: #2a78d6; --mse: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --ce: #3987e5; --mse: #e66767;
    }}
  }}
  .title {{ font-size: 15.5px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .ax {{ font-size: 11.5px; fill: var(--muted); }}
  .grid {{ stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 4; }}
  .ce {{ fill: none; stroke: var(--ce); stroke-width: 2.6; }}
  .mse {{ fill: none; stroke: var(--mse); stroke-width: 2.4; stroke-dasharray: 6 4; }}
</style>
<text class="title" x="{pad_l}" y="26">{esc("Recovering from a confident wrong start (b_out = [+4.5, −4.5, −4.5])")}</text>
<text class="sub" x="{pad_l}" y="46">{esc("Solid blue = Softmax + Cross-Entropy (blame = prob − target)   ·   Dashed red = Sigmoid + Squared Error (stalls on flat tail)")}</text>
{chr(10).join(grids)}
<polyline class="mse" points="{mse_pts}"/>
<polyline class="ce" points="{ce_pts}"/>
<text class="ax" x="{pad_l + pw / 2:.1f}" y="{H - 10}" text-anchor="middle">Epoch</text>
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", nargs=2, default=["petal_length", "petal_width"],
                        choices=ALL_FEATURES, help="which two flower measurements to plot")
    parser.add_argument("--all-features", action="store_true",
                        help="use all 4 measurements at once (4 inputs -> hidden -> 3)")
    parser.add_argument("--hidden", type=int, default=6, help="number of hidden sigmoid neurons")
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate")
    parser.add_argument("--epochs", type=int, default=400, help="passes over the 120 training flowers")
    parser.add_argument("--batch-size", type=int, default=16, help="flowers averaged per weight update")
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    parser.add_argument("--trace", action="store_true", help="print mini-batch #1 numbers + slope check")
    parser.add_argument("--compare-losses", action="store_true",
                        help="compare Softmax + Cross-Entropy against Lesson 02's Sigmoid + Squared Error")
    parser.add_argument("--no-svg", action="store_true", help="skip writing SVG figures")
    args = parser.parse_args()

    features = ALL_FEATURES if args.all_features else list(args.features)
    X_train, y_train, X_test, y_test, orig_indices = load_iris_split(features)

    if args.trace:
        print_trace(features, args.hidden, args.lr, args.batch_size, args.seed,
                    X_train, y_train, orig_indices)
        return

    if args.compare_losses:
        print("=" * 76)
        print(" HEAD-TO-HEAD: Softmax + Cross-Entropy  vs  Sigmoid + Squared Error")
        print(" Starting both networks confidently wrong: b_out = [+4.5, -4.5, -4.5]")
        print("=" * 76)
        ce_acc, mse_acc = run_loss_comparison(
            X_train, y_train, X_test, y_test,
            hidden=args.hidden, lr=0.25, epochs=120, batch_size=args.batch_size, seed=args.seed,
        )
        print("   Epoch | Softmax + Cross-Entropy | Sigmoid + Squared Error")
        print("   ------+-------------------------+------------------------")
        for ep in (0, 1, 5, 10, 20, 40, 80, 120):
            print(f"   {ep:5d} |         {ce_acc[ep]:6.1%}          |         {mse_acc[ep]:6.1%}")
        if not args.no_svg:
            out = os.path.join(IMAGES_DIR, "softmax_vs_mse.svg")
            write_loss_comparison_svg(ce_acc, mse_acc, out)
            print(f"\n Wrote {os.path.relpath(out, HERE)}")
        return

    print("=" * 76)
    print(" ALL THREE IRIS SPECIES (1936/1989): Multi-Class Softmax & Mini-Batches")
    print("=" * 76)
    print(f" Features ({len(features)}) : {', '.join(features)}")
    print(f" Split        : {len(X_train)} training flowers, {len(X_test)} unseen test flowers")
    print(f" Settings     : hidden={args.hidden}, lr={args.lr}, batch_size={args.batch_size}, epochs={args.epochs}, seed={args.seed}")

    # Part A: Linear baseline (no hidden layer)
    lin = LinearSoftmax(len(features), 3, learning_rate=args.lr, seed=args.seed)
    lin.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size, shuffle_seed=args.seed)
    lin_tr, lin_te = lin.accuracy(X_train, y_train), lin.accuracy(X_test, y_test)
    n_lin_params = len(features) * 3 + 3
    print(f"\n Part A — Linear softmax (no hidden layer, {n_lin_params} weights):")
    print(f"   train accuracy = {lin_tr:.1%}   test accuracy = {lin_te:.1%}   final loss = {lin.loss(X_train, y_train):.4f}")

    # Part B: Hidden-layer softmax network
    net = SoftmaxNetwork(len(features), args.hidden, 3, learning_rate=args.lr, seed=args.seed)
    n_params = len(features) * args.hidden + args.hidden + args.hidden * 3 + 3
    print(f"\n Part B — Multi-layer softmax ({len(features)} -> {args.hidden} -> 3, {n_params} weights):")
    checkpoints = {1, 10, 50, 100, 200, args.epochs}

    def on_epoch(ep, avg_loss, m):
        if ep in checkpoints:
            print(f"   epoch {ep:4d} | train loss {avg_loss:.4f} | "
                  f"train acc {m.accuracy(X_train, y_train):6.1%} | test acc {m.accuracy(X_test, y_test):6.1%}")

    net.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size,
              shuffle_seed=args.seed, on_epoch=on_epoch)

    preds = [net.predict(x) for x in X_test]
    cm = confusion_matrix(y_test, preds, 3)
    print_confusion(cm)

    if len(features) == 2:
        xs = [p[0] for p in X_train + X_test]
        ys = [p[1] for p in X_train + X_test]
        x_range = (min(xs) - 0.3, max(xs) + 0.3)
        y_range = (min(ys) - 0.2, max(ys) + 0.2)
        print(f"\n 2D territory map ({features[1]} vertical vs {features[0]} horizontal):")
        print("   S = setosa ('.')   V = versicolor (':')   G = virginica (' ')")
        print(ascii_territory_map(net.predict, X_train + X_test, y_train + y_test,
                                  x_range, y_range, point_chars=CHARS))

        if not args.no_svg and features == ["petal_length", "petal_width"] and args.hidden == 6 and args.seed == 1:
            iris_svg = os.path.join(IMAGES_DIR, "iris_territories.svg")
            write_iris_svg(net, X_train, y_train, X_test, y_test,
                           features[0], features[1], net.accuracy(X_test, y_test), iris_svg)
            ce_acc, mse_acc = run_loss_comparison(
                X_train, y_train, X_test, y_test,
                hidden=args.hidden, lr=0.25, epochs=120, batch_size=args.batch_size, seed=args.seed,
            )
            loss_svg = os.path.join(IMAGES_DIR, "softmax_vs_mse.svg")
            write_loss_comparison_svg(ce_acc, mse_acc, loss_svg)
            print(f"\n Saved SVG figures to docs/images/")


if __name__ == "__main__":
    main()
