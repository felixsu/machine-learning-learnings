"""
Experiments 3 & 4: The Shift Test & Parameter Count (Lesson 04 MLP vs Lesson 05 CNN).

Lesson 04 ended with a sharp failure mode: shifting a drawn '7' by just 2 rows
fooled the 79,510-weight MLP into guessing '2' at 97% confidence.

Here we put Lesson 04's plain MLP and Lesson 05's 5,142-weight TinyLeNet head
to head on the exact same 10,000 MNIST test digits shifted sideways by
dx = -4 .. +4 pixels (including the headline +/-3 pixel shift test), plus
Lesson 04's uncentered `my_digit.txt` drawing!

Run:
    python3 shift_test.py
    python3 shift_test.py --no-svg
"""

import argparse
from html import escape as esc
import os
import numpy as np

from cnn import TinyLeNet
from mnist_data import (
    LESSON_04_DIR,
    load_lesson04_network_module,
    load_mnist_images,
    shift_images,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CNN_MODEL_PATH = os.path.join(HERE, "data", "trained_cnn.npz")
MLP_MODEL_PATH = os.path.join(LESSON_04_DIR, "data", "trained_model.npz")
SHIFTS = [-4, -3, -2, -1, 0, 1, 2, 3, 4]


def load_or_train_mlp(X_train, y_train):
    """Load Lesson 04's trained MLP (or train it with Lesson 04's defaults if absent)."""
    l4 = load_lesson04_network_module()
    if os.path.isfile(MLP_MODEL_PATH):
        return l4.DigitNetwork.load(MLP_MODEL_PATH)
    print("  [info] Lesson 04 model not saved yet; training default 784->100->10 MLP (20 epochs)...")
    net = l4.DigitNetwork(784, 100, 10, learning_rate=0.5, seed=1)
    net.train(X_train.reshape(-1, 784), y_train, epochs=20, batch_size=64, shuffle_seed=1)
    os.makedirs(os.path.dirname(MLP_MODEL_PATH), exist_ok=True)
    net.save(MLP_MODEL_PATH)
    return net


def load_or_train_cnn(X_train, y_train, train_size=60000, epochs=6):
    """Load Lesson 05's trained CNN (or train it with default params if absent)."""
    if os.path.isfile(CNN_MODEL_PATH):
        return TinyLeNet.load(CNN_MODEL_PATH)
    print(f"  [info] Lesson 05 CNN not saved yet; training TinyLeNet ({train_size:,} imgs, {epochs} epochs)...")
    net = TinyLeNet(learning_rate=0.05, seed=1)
    net.train(X_train[:train_size], y_train[:train_size], epochs=epochs, batch_size=64, shuffle_seed=1)
    os.makedirs(os.path.dirname(CNN_MODEL_PATH), exist_ok=True)
    net.save(CNN_MODEL_PATH)
    return net


def load_my_digit_raw():
    """Read Lesson 04's `my_digit.txt` without centering (the exact drawing that fooled the MLP)."""
    path = os.path.join(LESSON_04_DIR, "my_digit.txt")
    if not os.path.isfile(path):
        return None
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\n")
            if stripped.startswith(";") or not stripped:
                continue
            rows.append(stripped)
            if len(rows) == 28:
                break
    if len(rows) != 28:
        return None
    grid = np.zeros((28, 28), dtype=np.float64)
    shades = {" ": 0.0, ".": 0.0, ":": 0.35, "-": 0.4, "+": 0.6, "*": 0.8, "#": 1.0, "@": 1.0}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row[:28]):
            grid[r, c] = shades.get(ch, 1.0 if ch != " " else 0.0)
    return grid


def evaluate_shift_sweep(cnn_net, mlp_net, X_test, y_test, shifts=SHIFTS):
    """Return list of dicts with horizontal shift dx and both models' accuracies."""
    results = []
    for dx in shifts:
        X_shifted = shift_images(X_test, dx=dx, dy=0)
        cnn_acc = cnn_net.accuracy(X_shifted, y_test)
        mlp_acc = mlp_net.accuracy(X_shifted.reshape(-1, 784), y_test)
        results.append({"dx": int(dx), "cnnAcc": cnn_acc, "mlpAcc": mlp_acc})
    return results


def write_shift_svg(results, cnn_params, mlp_params, out_path):
    """Save a dual-line SVG comparing CNN vs MLP test accuracy across horizontal shifts."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    width, height = 740, 380
    left, right, top, bottom = 74, 30, 74, 62
    pw = width - left - right
    ph = height - top - bottom

    xs = [r["dx"] for r in results]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = 0.0, 100.0

    def sx(dx):
        return left + (dx - x_min) / max(1, (x_max - x_min)) * pw

    def sy(pct):
        return top + (1.0 - (pct - y_min) / (y_max - y_min)) * ph

    parts = []
    # Highlight ±3 px columns
    for dx in (-3, 3):
        x = sx(dx)
        parts.append(f'<rect class="hi" x="{x - 18:.1f}" y="{top}" width="36" height="{ph}" rx="4"/>')

    # Horizontal gridlines
    for pct in (0, 20, 40, 60, 80, 100):
        y = sy(pct)
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{pct}%</text>')

    # Vertical ticks & zero center line
    for dx in xs:
        x = sx(dx)
        cls = "zero" if dx == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}"/>')
        lbl = f"{dx:+d} px" if dx != 0 else "0 px"
        parts.append(f'<text class="tick" x="{x:.1f}" y="{top + ph + 20}" text-anchor="middle">{lbl}</text>')

    # Series paths
    cnn_pts = " ".join(f"{sx(r['dx']):.1f},{sy(r['cnnAcc'] * 100):.1f}" for r in results)
    mlp_pts = " ".join(f"{sx(r['dx']):.1f},{sy(r['mlpAcc'] * 100):.1f}" for r in results)
    parts.append(f'<polyline class="line-mlp" points="{mlp_pts}"/>')
    parts.append(f'<polyline class="line-cnn" points="{cnn_pts}"/>')

    # Point dots + labels at -3, 0, +3
    for r in results:
        x = sx(r["dx"])
        yc = sy(r["cnnAcc"] * 100)
        ym = sy(r["mlpAcc"] * 100)
        parts.append(f'<circle class="dot-mlp" cx="{x:.1f}" cy="{ym:.1f}" r="4.5"/>')
        parts.append(f'<circle class="dot-cnn" cx="{x:.1f}" cy="{yc:.1f}" r="4.5"/>')
        if r["dx"] in (-3, 0, 3):
            parts.append(f'<text class="val-cnn" x="{x:.1f}" y="{yc - 10:.1f}" text-anchor="middle">{r["cnnAcc"] * 100:.1f}%</text>')
            parts.append(f'<text class="val-mlp" x="{x:.1f}" y="{ym + 18:.1f}" text-anchor="middle">{r["mlpAcc"] * 100:.1f}%</text>')

    # Axis title + legend
    parts.append(f'<text class="axis" x="{left + pw / 2:.1f}" y="{height - 14}" text-anchor="middle">Horizontal shift applied to all 10,000 MNIST test digits</text>')
    parts.append(f'<text class="axis" transform="translate(20,{top + ph / 2:.1f}) rotate(-90)" text-anchor="middle">Test accuracy (%)</text>')

    # Legend top-right inside plot
    lx, ly = left + 16, top + ph - 52
    parts.append(f'<rect class="leg-bg" x="{lx}" y="{ly}" width="295" height="44" rx="6"/>')
    parts.append(f'<line class="line-cnn" x1="{lx + 10}" y1="{ly + 14}" x2="{lx + 34}" y2="{ly + 14}"/>')
    parts.append(f'<text class="leg" x="{lx + 42}" y="{ly + 18}">Lesson 05 CNN ({cnn_params:,} weights)</text>')
    parts.append(f'<line class="line-mlp" x1="{lx + 10}" y1="{ly + 32}" x2="{lx + 34}" y2="{ly + 32}"/>')
    parts.append(f'<text class="leg" x="{lx + 42}" y="{ly + 36}">Lesson 04 MLP ({mlp_params:,} weights)</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="CNN vs MLP accuracy when MNIST test digits are shifted sideways">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #dddcd6;
    --ink: #0b0b0b; --muted: #52514e; --c0: #2a78d6; --c1: #eb6834;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #353532;
      --ink: #f0efec; --muted: #c3c2b7; --c0: #3987e5; --c1: #d95926;
    }}
  }}
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .axis {{ font-size: 12px; font-weight: 600; fill: var(--muted); }}
  .tick {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grid {{ stroke: var(--border); stroke-width: 1; }}
  .zero {{ stroke: var(--muted); stroke-width: 1.2; stroke-dasharray: 3 3; }}
  .hi {{ fill: var(--c0); fill-opacity: 0.08; }}
  .line-cnn {{ fill: none; stroke: var(--c0); stroke-width: 2.8; }}
  .line-mlp {{ fill: none; stroke: var(--c1); stroke-width: 2.4; stroke-dasharray: 7 4; }}
  .dot-cnn {{ fill: var(--c0); }}
  .dot-mlp {{ fill: var(--c1); }}
  .val-cnn {{ font-size: 11px; font-weight: 700; fill: var(--c0); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .val-mlp {{ font-size: 11px; font-weight: 700; fill: var(--c1); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .leg-bg {{ fill: var(--canvas); stroke: var(--border); stroke-width: 1; }}
  .leg {{ font-size: 12px; fill: var(--ink); }}
</style>
<text class="title" x="{left}" y="28">{esc("The Shift Test: Lesson 05 CNN vs Lesson 04 MLP on shifted test digits")}</text>
<text class="sub" x="{left}" y="48">{esc("Both models trained on standard centered MNIST only. Shaded columns highlight the ±3 pixel shift test.")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/shift_comparison.svg")
    args = parser.parse_args()

    (X_train, y_train), (X_test, y_test) = load_mnist_images()
    mlp_net = load_or_train_mlp(X_train, y_train)
    cnn_net = load_or_train_cnn(X_train, y_train)

    mlp_params = int(mlp_net.w_hidden.size + mlp_net.b_hidden.size + mlp_net.w_out.size + mlp_net.b_out.size)
    cnn_params = cnn_net.parameter_count()

    print("=" * 74)
    print(" Parameter Count & Shift Robustness: Lesson 04 MLP vs Lesson 05 CNN")
    print("=" * 74)
    print(f" Lesson 04 MLP (784->100->10) : {mlp_params:6,d} parameters")
    print(f" Lesson 05 CNN (TinyLeNet)    : {cnn_params:6,d} parameters  ({mlp_params / cnn_params:.1f}x smaller!)\n")

    results = evaluate_shift_sweep(cnn_net, mlp_net, X_test, y_test)

    print("  Horizontal shift | Lesson 04 MLP | Lesson 05 CNN | CNN advantage")
    print("  -----------------+---------------+---------------+--------------")
    for r in results:
        dx = r["dx"]
        diff = (r["cnnAcc"] - r["mlpAcc"]) * 100.0
        mark = "  <-- 3px shift test" if abs(dx) == 3 else ""
        print(f"      {dx:+2d} pixels    |    {r['mlpAcc']:6.2%}     |    {r['cnnAcc']:6.2%}     |  {diff:+6.2f} pts{mark}")

    # Vertical shift (-2 rows) and Lesson 04's uncentered `my_digit.txt`
    X_up2 = shift_images(X_test, dx=0, dy=-2)
    mlp_up2 = mlp_net.accuracy(X_up2.reshape(-1, 784), y_test)
    cnn_up2 = cnn_net.accuracy(X_up2, y_test)
    print(f"\n  Vertical shift (-2 rows): MLP {mlp_up2:.2%}  vs  CNN {cnn_up2:.2%} ({(cnn_up2 - mlp_up2) * 100:+.2f} pts)")

    raw_7 = load_my_digit_raw()
    if raw_7 is not None:
        _, mlp_probs = mlp_net.forward(raw_7.reshape(1, 784))
        cnn_probs = cnn_net.forward(raw_7.reshape(1, 1, 28, 28))
        mlp_p, cnn_p = mlp_probs[0], cnn_probs[0]
        mg, cg = int(np.argmax(mlp_p)), int(np.argmax(cnn_p))
        print(f"\n  Lesson 04 `my_digit.txt` (--no-center, true digit = 7):")
        print(f"    Lesson 04 MLP : predicts {mg} ({mlp_p[mg]:.2%})  [P(7) = {mlp_p[7]:.2%}]")
        print(f"    Lesson 05 CNN : predicts {cg} ({cnn_p[cg]:.2%})  [P(7) = {cnn_p[7]:.2%}]")

    if not args.no_svg:
        out_path = os.path.join(HERE, "docs", "images", "shift_comparison.svg")
        write_shift_svg(results, cnn_params, mlp_params, out_path)
        print(f"\n  Saved figure -> {os.path.relpath(out_path, HERE)}")


if __name__ == "__main__":
    main()
