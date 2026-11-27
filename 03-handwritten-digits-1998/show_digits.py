"""
Print MNIST test digits as ASCII art with the network's 10 probabilities,
and inspect the examples that fool the model most badly.

Run:
    python3 show_digits.py                   # 5 sample test digits + 5 hardest mistakes
    python3 show_digits.py --mistakes        # focus on the model's most confident mistakes
    python3 show_digits.py --digit 4         # show examples of digit 4
    python3 show_digits.py --count 8 --seed 7
"""

import argparse
from html import escape as esc
import os
import numpy as np

from mnist_loader import ascii_digit, load_mnist
from network import DigitNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "data", "trained_model.npz")


def load_or_train(X_train, y_train):
    if os.path.isfile(MODEL_PATH):
        return DigitNetwork.load(MODEL_PATH)
    print(" No saved model found at data/trained_model.npz — training default model first (~4s)...")
    net = DigitNetwork(784, 100, 10, learning_rate=0.5, seed=1)
    net.train(X_train, y_train, epochs=20, batch_size=64, shuffle_seed=1)
    net.save(MODEL_PATH)
    return net


def print_example(idx, pixels, truth, probs):
    guess = int(np.argmax(probs))
    verdict = "CORRECT" if guess == truth else f"WRONG (thought {guess})"
    art_lines = ascii_digit(pixels, indent="", wide=True, crop=3).splitlines()

    print(f"\n Test image #{idx} — true digit: {truth}   model's answer: {guess} "
          f"({probs[guess]:.1%})  [{verdict}]")
    bar_lines = ["  Softmax probabilities:"]
    for d in range(10):
        p = float(probs[d])
        bar = "#" * int(round(p * 24))
        note = ""
        if d == truth and d == guess:
            note = " <-- guess & truth"
        elif d == truth:
            note = " <-- truth"
        elif d == guess:
            note = " <-- guess"
        bar_lines.append(f"    {d}: {p:6.2%} |{bar:<24s}|{note}")

    total_rows = max(len(art_lines), len(bar_lines))
    pad_left = " " * len(art_lines[0])
    for r in range(total_rows):
        left = art_lines[r] if r < len(art_lines) else pad_left
        right = bar_lines[r] if r < len(bar_lines) else ""
        print(f"   {left}  {right}")


def write_samples_svg(X_test, y_test, probs_all, out_path):
    """Save a 2-row SVG: 6 clean predictions on top, 6 confident mistakes below."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    preds = np.argmax(probs_all, axis=1)
    conf = probs_all[np.arange(len(y_test)), preds]

    # Row 1: first clean test example of digits 0, 2, 3, 5, 7, 9
    good_ids = []
    for d in (0, 2, 3, 5, 7, 9):
        match = np.where((y_test == d) & (preds == d) & (conf > 0.97))[0]
        good_ids.append(int(match[0]))

    # Row 2: 6 most confident mistakes
    wrong_mask = np.where(preds != y_test)[0]
    wrong_sorted = wrong_mask[np.argsort(-conf[wrong_mask])]
    bad_ids = [int(i) for i in wrong_sorted[:6]]

    cols = 6
    px = 4
    tile = 28 * px
    gap_x = 20
    left = 28
    row_y = [82, 266]
    width = left * 2 + cols * tile + (cols - 1) * gap_x
    height = 428

    parts = [
        f'<text class="sec" x="{left}" y="{row_y[0] - 24}">Correctly read test digits</text>',
        f'<text class="sec" x="{left}" y="{row_y[1] - 24}">Hardest test mistakes (ambiguous human handwriting)</text>',
    ]

    for row_idx, indices in enumerate((good_ids, bad_ids)):
        oy = row_y[row_idx]
        for c_idx, idx in enumerate(indices):
            ox = left + c_idx * (tile + gap_x)
            truth = int(y_test[idx])
            guess = int(preds[idx])
            p_guess = float(probs_all[idx, guess])
            p_truth = float(probs_all[idx, truth])
            ok = guess == truth
            label_cls = "ok" if ok else "bad"
            caption = f"says {guess} ({p_guess:.0%})" if ok else f"says {guess} ({p_guess:.0%}), true {truth}"
            parts.append(f'<text class="{label_cls}" x="{ox + tile / 2}" y="{oy - 7}" text-anchor="middle">{esc(caption)}</text>')
            parts.append(f'<rect class="bg" x="{ox}" y="{oy}" width="{tile}" height="{tile}"/>')
            grid = X_test[idx].reshape(28, 28)
            for r in range(28):
                for c in range(28):
                    v = float(grid[r, c])
                    if v < 0.04:
                        continue
                    parts.append(
                        f'<rect class="ink" x="{ox + c * px}" y="{oy + r * px}" '
                        f'width="{px}" height="{px}" fill-opacity="{v:.2f}"/>'
                    )
            parts.append(f'<rect class="frame" x="{ox}" y="{oy}" width="{tile}" height="{tile}"/>')
            sub = f"test #{idx}" if ok else f"test #{idx} · P({truth})={p_truth:.0%}"
            parts.append(f'<text class="tiny" x="{ox + tile / 2}" y="{oy + tile + 14}" text-anchor="middle">{esc(sub)}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Sample MNIST predictions and hardest mistakes">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #d5d4ce;
    --ink: #0b0b0b; --muted: #52514e; --good: #0a7d0a; --bad: #c03030;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #3a3a36;
      --ink: #f0efec; --muted: #c3c2b7; --good: #3cc23c; --bad: #e66767;
    }}
  }}
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .sec {{ font-size: 13.5px; font-weight: 700; fill: var(--ink); }}
  .ok {{ font-size: 12px; font-weight: 600; fill: var(--good); }}
  .bad {{ font-size: 12px; font-weight: 600; fill: var(--bad); }}
  .tiny {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .bg {{ fill: var(--canvas); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .ink {{ fill: var(--ink); }}
</style>
<text class="title" x="{left}" y="28">{esc("Real MNIST test digits and the model's guesses")}</text>
<text class="sub" x="{left}" y="46">{esc("Even at ~97.6% accuracy, some human digits are genuinely ambiguous without stroke-order context.")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=4, help="how many digits to print")
    parser.add_argument("--digit", type=int, choices=range(10), help="filter by true digit (0..9)")
    parser.add_argument("--mistakes", action="store_true", help="only show misclassified test digits")
    parser.add_argument("--seed", type=int, default=1, help="random sample seed")
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/mnist_samples.svg")
    args = parser.parse_args()

    (X_train, y_train), (X_test, y_test) = load_mnist()
    net = load_or_train(X_train, y_train)
    _, probs_all = net.forward(X_test)
    preds = np.argmax(probs_all, axis=1)
    conf = probs_all[np.arange(len(y_test)), preds]

    print("=" * 74)
    print(f" Looking at test predictions (overall test accuracy: {np.mean(preds == y_test):.2%})")
    print("=" * 74)

    candidates = np.arange(len(y_test))
    if args.digit is not None:
        candidates = candidates[y_test[candidates] == args.digit]

    if args.mistakes:
        wrong = candidates[preds[candidates] != y_test[candidates]]
        # Sort by highest wrong confidence first — the most surprising mistakes!
        wrong = wrong[np.argsort(-conf[wrong])]
        chosen = wrong[:args.count]
        print(f" Showing top {len(chosen)} most confident mistakes:")
        for idx in chosen:
            print_example(int(idx), X_test[idx], int(y_test[idx]), probs_all[idx])
    else:
        rng = np.random.default_rng(args.seed)
        chosen = rng.choice(candidates, size=min(args.count, len(candidates)), replace=False)
        for idx in chosen:
            print_example(int(idx), X_test[idx], int(y_test[idx]), probs_all[idx])

        wrong = candidates[preds[candidates] != y_test[candidates]]
        wrong = wrong[np.argsort(-conf[wrong])]
        if len(wrong) > 0:
            print("\n" + "-" * 74)
            print(" Plus the 2 most confident MISTAKES on the test set:")
            print("-" * 74)
            for idx in wrong[:2]:
                print_example(int(idx), X_test[idx], int(y_test[idx]), probs_all[idx])

    if not args.no_svg and args.digit is None and not args.mistakes and args.seed == 1:
        svg_path = os.path.join(HERE, "docs", "images", "mnist_samples.svg")
        write_samples_svg(X_test, y_test, probs_all, svg_path)
        print(f"\n Wrote {os.path.relpath(svg_path, HERE)}\n")


if __name__ == "__main__":
    main()
