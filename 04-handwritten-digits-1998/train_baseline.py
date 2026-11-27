"""
Baseline experiment: NO hidden layer (784 pixels -> 10 neurons + softmax).

Before giving the network a hidden layer, check how far a "Lesson 01-style"
linear model gets on MNIST. Each of the 10 output neurons has 784 weights —
one per pixel — so it can only learn ONE average template for its digit.

Run:
    python3 train_baseline.py
    python3 train_baseline.py --epochs 25 --lr 0.3
    python3 train_baseline.py --no-svg
"""

import argparse
from html import escape as esc
import os
import numpy as np

from mnist_loader import ascii_weight_map, load_mnist
from network import LinearClassifier

HERE = os.path.dirname(os.path.abspath(__file__))


def write_templates_svg(W, test_acc, out_path):
    """Save the 10 linear class templates as a light/dark-aware SVG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cols, rows = 5, 2
    cell_px = 4
    tile = 28 * cell_px
    gap_x, gap_y = 22, 36
    left, top = 28, 74
    width = left * 2 + cols * tile + (cols - 1) * gap_x
    height = top + rows * tile + (rows - 1) * gap_y + 44

    scale = float(np.percentile(np.abs(W), 99)) or 1.0
    parts = []
    for d in range(10):
        r_idx, c_idx = divmod(d, cols)
        ox = left + c_idx * (tile + gap_x)
        oy = top + r_idx * (tile + gap_y)
        parts.append(f'<text class="ptitle" x="{ox + tile / 2:.1f}" y="{oy - 8}" text-anchor="middle">digit {d}</text>')
        parts.append(f'<rect class="bg" x="{ox}" y="{oy}" width="{tile}" height="{tile}"/>')
        grid = W[:, d].reshape(28, 28)
        for r in range(28):
            for c in range(28):
                v = float(np.clip(grid[r, c] / scale, -1.0, 1.0))
                if abs(v) < 0.08:
                    continue
                cls = "pos" if v > 0 else "neg"
                op = min(1.0, abs(v))
                parts.append(
                    f'<rect class="{cls}" x="{ox + c * cell_px}" y="{oy + r * cell_px}" '
                    f'width="{cell_px}" height="{cell_px}" fill-opacity="{op:.2f}"/>'
                )
        parts.append(f'<rect class="frame" x="{ox}" y="{oy}" width="{tile}" height="{tile}"/>')

    legend_y = height - 16
    parts.append(
        f'<text class="sub" x="{left}" y="{legend_y}">'
        f'Blue = bright pixel votes FOR this digit · Red = bright pixel votes AGAINST it · '
        f'Test accuracy: {test_acc:.2%}</text>'
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Ten learned linear templates for digits 0 to 9">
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
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .ptitle {{ font-size: 13px; font-weight: 600; fill: var(--ink); }}
  .bg {{ fill: var(--canvas); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .pos {{ fill: var(--pos); }}
  .neg {{ fill: var(--neg); }}
</style>
<text class="title" x="{left}" y="28">{esc("Linear baseline (no hidden layer): one 28×28 template per digit")}</text>
<text class="sub" x="{left}" y="47">{esc("Each output neuron has 784 weights — it can only match one blurry average shape per digit.")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def print_side_by_side_templates(W, digits):
    """Print several 24x24 cropped weight templates side by side."""
    maps = [ascii_weight_map(W[:, d], crop=4) for d in digits]
    width = len(maps[0][0])
    header = "   ".join(f"digit {d}".center(width + 2) for d in digits)
    border = "   ".join("+" + "-" * width + "+" for _ in digits)
    print("   " + header)
    print("   " + border)
    for row_idx in range(len(maps[0])):
        print("   " + "   ".join(f"|{m[row_idx]}|" for m in maps))
    print("   " + border)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lr", type=float, default=0.5, help="learning rate")
    parser.add_argument("--epochs", type=int, default=15, help="passes over the 60,000 images")
    parser.add_argument("--batch-size", type=int, default=64, help="images per weight update")
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/linear_templates.svg")
    args = parser.parse_args()

    (X_train, y_train), (X_test, y_test) = load_mnist()
    model = LinearClassifier(784, 10, learning_rate=args.lr, seed=args.seed)

    print("=" * 74)
    print(" Baseline: NO hidden layer (784 pixels -> 10 softmax neurons)")
    print("=" * 74)
    print(f" Dataset   : {len(X_train):,} training images, {len(X_test):,} test images (28x28 = 784 pixels)")
    print(f" Parameters: 784 x 10 weights + 10 biases = {model.W.size + model.b.size:,} numbers")
    print(f" Random start test accuracy: {model.accuracy(X_test, y_test):.2%}  (guessing randomly = 10.00%)\n")

    checkpoints = {1, 2, 3, 5, 10, args.epochs}
    print("    epoch | train loss | train acc | test acc")
    print("    ------+------------+-----------+---------")

    def report(epoch, loss, m):
        if epoch in checkpoints:
            tr_acc = m.accuracy(X_train, y_train)
            te_acc = m.accuracy(X_test, y_test)
            print(f"    {epoch:5d} |   {loss:7.4f}  |  {tr_acc:7.2%}  | {te_acc:7.2%}")

    model.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size,
                shuffle_seed=args.seed, on_epoch=report)

    train_acc = model.accuracy(X_train, y_train)
    test_acc = model.accuracy(X_test, y_test)
    mistakes = int(round((1.0 - test_acc) * len(X_test)))

    print(f"\n Final result: {test_acc:.2%} on the 10,000 unseen test digits ({mistakes} mistakes).")
    print("\n What each output neuron learned ('#' = positive weight, '=' = negative weight):\n")
    print_side_by_side_templates(model.W, [0, 1, 2])
    print()
    print_side_by_side_templates(model.W, [3, 4, 8])
    print("""
 Why it plateaus around 92%:
   With no hidden layer, each digit gets ONLY ONE template. A '0' or '1' fits
   one template fairly well, so ~92% works! But people write '4', '7', '8' and
   '9' at different slants and stroke styles. Averaging them all into one blurry
   template leaves ~750–800 test digits misread.

 Next: run `python3 train_digits.py` to add a hidden layer of stroke detectors.
""")

    if not args.no_svg and args.lr == 0.5 and args.epochs == 15 and args.seed == 1:
        svg_path = os.path.join(HERE, "docs", "images", "linear_templates.svg")
        write_templates_svg(model.W, test_acc, svg_path)
        print(f" Wrote {os.path.relpath(svg_path, HERE)}\n")


if __name__ == "__main__":
    main()
