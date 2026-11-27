"""
Main experiment: train a multi-layer network to read handwritten digits (MNIST).

Architecture:
    784 pixel inputs  ->  100 hidden sigmoid neurons  ->  10 softmax outputs

Run:
    python3 train_digits.py                        # main run (~97.6% test accuracy)
    python3 train_digits.py --trace                # print step 1's softmax + blame math in detail
    python3 train_digits.py --train-size 1000      # watch OVERFITTING (100% train, ~88% test)
    python3 train_digits.py --hidden 32 --lr 0.5   # smaller hidden layer
"""

import argparse
from html import escape as esc
import os
import time
import numpy as np

from mnist_loader import ascii_digit, load_mnist
from network import DigitNetwork, confusion_matrix, cross_entropy_loss, one_hot

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "data", "trained_model.npz")


def print_trace(seed, hidden, lr, batch_size, X_train, y_train):
    """Show every number of mini-batch step #1, focusing on its first image."""
    net = DigitNetwork(784, hidden, 10, learning_rate=lr, seed=seed)
    order = np.random.default_rng(seed).permutation(len(X_train))
    batch_ids = order[:batch_size]
    X_batch, y_batch = X_train[batch_ids], y_train[batch_ids]
    idx0 = int(batch_ids[0])
    x0, y0 = X_batch[0], int(y_batch[0])

    _, h_before, z_out, probs = net.forward_with_sums(X_batch)
    h_vec = h_before[0]
    z_vec = z_out[0]
    p_vec = probs[0]
    img_loss_before = float(-np.log(np.clip(p_vec[y0], 1e-12, 1.0)))
    batch_loss_before = cross_entropy_loss(probs, y_batch)

    print("\n" + "=" * 74)
    print(f" TRACE: mini-batch #1 ({batch_size} images), inspecting image #{idx0} (true digit = {y0})")
    print("=" * 74)
    print(ascii_digit(x0, indent="   ", wide=True, crop=4))
    nonzero = int(np.sum(x0 > 0))
    print(f"\n 1) INPUT: 28 x 28 = 784 numbers in [0, 1] ({nonzero} non-zero ink pixels)")
    print(f"    Starting weights scaled by 1/sqrt(784) = {1 / np.sqrt(784):.4f} so sums stay near 0.")

    print(f"\n 2) HIDDEN LAYER ({hidden} sigmoid neurons): h = sigmoid(x @ w_hidden + b_hidden)")
    print("    First 5 hidden activations: [" + ", ".join(f"{v:.4f}" for v in h_vec[:5]) + ", ...]")
    print(f"    Range across all {hidden} hidden neurons: min {h_vec.min():.4f}, max {h_vec.max():.4f}")

    print("\n 3) OUTPUT SCORES + SOFTMAX (on this image): turn 10 scores into probabilities")
    z_max = float(z_vec.max())
    exps = np.exp(z_vec - z_max)
    exp_sum = float(exps.sum())
    print(f"    max raw score = {z_max:+.4f}  (subtracted before exp() for numerical safety)")
    print(f"    sum of exp(score - max) = {exp_sum:.4f}\n")
    print("    digit | raw score z | exp(z - max) | probability | target | blame (prob - target)")
    print("    ------+-------------+--------------+-------------+--------+----------------------")
    targets = one_hot([y0], 10)[0]
    for d in range(10):
        mark = " <-- true digit" if d == y0 else ""
        blame = p_vec[d] - targets[d]
        print(
            f"      {d}   |   {z_vec[d]:+8.4f}  |    {exps[d]:8.4f}  |   {p_vec[d]:8.4f}  |"
            f"   {int(targets[d])}    |   {blame:+8.4f}{mark}"
        )

    print("\n 4) CROSS-ENTROPY LOSS")
    print(f"    This image's loss : -log(prob of digit {y0}) = -log({p_vec[y0]:.4f}) = {img_loss_before:.4f}")
    print(f"    Mini-batch average: {batch_loss_before:.4f} across all {batch_size} images in batch #1")

    net.train_batch(X_batch, y_batch)
    _, probs_after = net.forward(X_batch)
    p_after_0 = float(probs_after[0, y0])
    img_loss_after = float(-np.log(np.clip(p_after_0, 1e-12, 1.0)))
    batch_loss_after = cross_entropy_loss(probs_after, y_batch)
    print(f"\n 5) AFTER MINI-BATCH #1 UPDATE (averaged over {batch_size} images, lr = {lr}):")
    print(f"    Image #{idx0} P(digit {y0}) : {p_vec[y0]:.4f} -> {p_after_0:.4f}  (loss {img_loss_before:.4f} -> {img_loss_after:.4f})")
    print(f"    Batch #1 average loss  : {batch_loss_before:.4f} -> {batch_loss_after:.4f}\n")


def print_confusion_matrix(cm):
    """Pretty-print the 10x10 confusion matrix in the terminal."""
    print("    true \\ pred |" + "".join(f"{d:5d}" for d in range(10)) + " | row acc")
    print("    ------------+" + "-" * 50 + "+--------")
    for r in range(10):
        row_total = int(cm[r].sum())
        row_acc = cm[r, r] / row_total if row_total else 0.0
        cells = []
        for c in range(10):
            v = int(cm[r, c])
            cells.append(f"{'.':>5s}" if v == 0 else f"{v:5d}")
        print(f"         {r}      |" + "".join(cells) + f" | {row_acc:6.1%}")


def write_confusion_svg(cm, test_acc, out_path):
    """Save the 10x10 confusion matrix on the 10,000 test digits as SVG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cell = 44
    left, top = 74, 88
    width = left + 10 * cell + 34
    height = top + 10 * cell + 46

    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    max_err = int(off_diag.max()) or 1

    parts = [
        f'<text class="axis" x="{left + 5 * cell}" y="{top - 28}" text-anchor="middle">Predicted digit</text>',
        f'<text class="axis" transform="translate(22,{top + 5 * cell}) rotate(-90)" text-anchor="middle">True digit</text>',
    ]
    for d in range(10):
        parts.append(f'<text class="hdr" x="{left + d * cell + cell / 2}" y="{top - 8}" text-anchor="middle">{d}</text>')
        parts.append(f'<text class="hdr" x="{left - 10}" y="{top + d * cell + cell / 2 + 4}" text-anchor="end">{d}</text>')

    for r in range(10):
        for c in range(10):
            v = int(cm[r, c])
            x, y = left + c * cell, top + r * cell
            parts.append(f'<rect class="cell-bg" x="{x}" y="{y}" width="{cell}" height="{cell}"/>')
            if r == c and v > 0:
                op = 0.14 + 0.24 * (v / max(1, int(cm.diagonal().max())))
                parts.append(f'<rect class="diag" x="{x}" y="{y}" width="{cell}" height="{cell}" fill-opacity="{op:.2f}"/>')
            elif r != c and v > 0:
                op = 0.12 + 0.68 * (v / max_err)
                parts.append(f'<rect class="err" x="{x}" y="{y}" width="{cell}" height="{cell}" fill-opacity="{op:.2f}"/>')
            parts.append(f'<rect class="grid" x="{x}" y="{y}" width="{cell}" height="{cell}"/>')
            if v > 0:
                cls = "num-strong" if (r == c or v >= max_err * 0.45) else "num"
                parts.append(f'<text class="{cls}" x="{x + cell / 2}" y="{y + cell / 2 + 4}" text-anchor="middle">{v}</text>')

    mistakes = int(cm.sum() - cm.trace())
    parts.append(
        f'<text class="sub" x="{left}" y="{height - 14}">'
        f'Diagonal = correct ({int(cm.trace()):,} / {int(cm.sum()):,}, {test_acc:.2%}) · '
        f'Red off-diagonal = {mistakes} misclassified test digits</text>'
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Confusion matrix on 10,000 MNIST test digits">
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
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .axis {{ font-size: 12.5px; font-weight: 600; fill: var(--muted); }}
  .hdr {{ font-size: 13px; font-weight: 700; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .cell-bg {{ fill: var(--canvas); }}
  .grid {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .diag {{ fill: var(--pos); }}
  .err {{ fill: var(--neg); }}
  .num {{ font-size: 12px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .num-strong {{ font-size: 12px; font-weight: 700; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
<text class="title" x="{left}" y="28">{esc("Confusion matrix on 10,000 unseen MNIST test digits")}</text>
<text class="sub" x="{left}" y="47">{esc("784 → 100 → 10 network (20 epochs, batch size 64, lr 0.5, seed 1)")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, default=100, help="number of hidden neurons")
    parser.add_argument("--lr", type=float, default=0.5, help="learning rate")
    parser.add_argument("--epochs", type=int, default=20, help="passes over the training set")
    parser.add_argument("--batch-size", type=int, default=64, help="images per mini-batch update")
    parser.add_argument("--train-size", type=int, default=60000,
                        help="use fewer training images (e.g. 1000) to observe overfitting")
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    parser.add_argument("--trace", action="store_true",
                        help="print a full numerical walkthrough of step 1")
    parser.add_argument("--no-save", action="store_true", help="do not overwrite data/trained_model.npz")
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/confusion_matrix.svg")
    args = parser.parse_args()

    (X_train_full, y_train_full), (X_test, y_test) = load_mnist()
    train_size = max(10, min(len(X_train_full), args.train_size))
    X_train, y_train = X_train_full[:train_size], y_train_full[:train_size]

    if args.trace:
        print_trace(args.seed, args.hidden, args.lr, args.batch_size, X_train, y_train)

    net = DigitNetwork(784, args.hidden, 10, learning_rate=args.lr, seed=args.seed)
    n_params = net.w_hidden.size + net.b_hidden.size + net.w_out.size + net.b_out.size
    n_batches = (len(X_train) + args.batch_size - 1) // args.batch_size

    print("=" * 74)
    print(" Handwritten Digit Recognition (1989-1998): 784 -> "
          f"{args.hidden} -> 10")
    print("=" * 74)
    print(f" Data       : {len(X_train):,} training images, {len(X_test):,} held-out test images")
    print(f" Parameters : {n_params:,} ({net.w_hidden.size:,} hidden weights + {net.b_hidden.size} biases "
          f"+ {net.w_out.size:,} output weights + {net.b_out.size} biases)")
    print(f" Mini-batch : {args.batch_size} images/step -> {n_batches:,} weight updates per epoch")
    print(f" Before training: test loss {net.loss(X_test, y_test):.4f}, "
          f"test accuracy {net.accuracy(X_test, y_test):.2%}\n")

    print("    epoch | train loss | test loss | train acc | test acc")
    print("    ------+------------+-----------+-----------+---------")

    t0 = time.perf_counter()

    def report(epoch, train_loss, model):
        te_loss = model.loss(X_test, y_test)
        tr_acc = model.accuracy(X_train, y_train)
        te_acc = model.accuracy(X_test, y_test)
        print(f"    {epoch:5d} |   {train_loss:7.4f}  |  {te_loss:7.4f}  |  {tr_acc:7.2%}  | {te_acc:7.2%}")

    net.train(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size,
              shuffle_seed=args.seed, on_epoch=report)
    elapsed = time.perf_counter() - t0

    preds = net.predict(X_test)
    cm = confusion_matrix(y_test, preds, 10)
    train_acc = net.accuracy(X_train, y_train)
    test_acc = float(np.mean(preds == y_test))
    mistakes = int(len(y_test) - np.sum(preds == y_test))

    print(f"\n Finished {args.epochs} epochs in {elapsed:.1f}s.")
    print(f" Final accuracy: {train_acc:.2%} on training set, {test_acc:.2%} on test set "
          f"({mistakes} mistakes out of {len(y_test):,}).")
    if train_acc - test_acc > 0.04:
        print(f" Notice the {train_acc - test_acc:.1%} gap between training and test accuracy: "
              "that's OVERFITTING (memorising training digits instead of generalising).")

    print("\n Confusion matrix on the 10,000 unseen test digits ('.' = 0):\n")
    print_confusion_matrix(cm)

    # Top confused pairs (directed: true digit -> wrong prediction)
    pairs = [
        (int(cm[r, c]), r, c)
        for r in range(10) for c in range(10) if r != c and cm[r, c] > 0
    ]
    pairs.sort(reverse=True)
    print("\n Most common confusions (true digit -> predicted digit):")
    for count, truth, guess in pairs[:6]:
        print(f"   {truth} mistaken for {guess}: {count:2d} times")

    is_default = (
        args.hidden == 100 and args.lr == 0.5 and args.epochs == 20
        and args.batch_size == 64 and train_size == 60000 and args.seed == 1
    )
    if not args.no_save and is_default:
        net.save(MODEL_PATH)
        print(f"\n Saved trained weights to {os.path.relpath(MODEL_PATH, HERE)}")
    if not args.no_svg and is_default:
        svg_path = os.path.join(HERE, "docs", "images", "confusion_matrix.svg")
        write_confusion_svg(cm, test_acc, svg_path)
        print(f" Wrote {os.path.relpath(svg_path, HERE)}")
    print()


if __name__ == "__main__":
    main()
