"""
Look inside the trained network: draw each hidden neuron's 784 weights as a
28x28 picture to see what stroke, loop or curve it taught itself to detect.

Remember:
  * A linear model (no hidden layer) only gets 10 pictures — one per digit.
  * A hidden layer of 100 neurons invents 100 reusable STROKE DETECTORS
    (diagonal bars, top loops, bottom curves, blank centres...) and combines
    their votes to tell digits apart.

Run:
    python3 inspect_weights.py
    python3 inspect_weights.py --count 9
    python3 inspect_weights.py --no-svg
"""

import argparse
from html import escape as esc
import os
import numpy as np

from mnist_loader import ascii_weight_map, load_mnist
from network import DigitNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "data", "trained_model.npz")


def load_or_train():
    if os.path.isfile(MODEL_PATH):
        return DigitNetwork.load(MODEL_PATH)
    (X_train, y_train), _ = load_mnist()
    print(" No saved model found at data/trained_model.npz — training default model first (~4s)...")
    net = DigitNetwork(784, 100, 10, learning_rate=0.5, seed=1)
    net.train(X_train, y_train, epochs=20, batch_size=64, shuffle_seed=1)
    net.save(MODEL_PATH)
    return net


def top_neurons_by_influence(net, count):
    """Pick the hidden neurons with the strongest outgoing votes (`w_out`)."""
    strength = np.linalg.norm(net.w_out, axis=1)
    return [int(j) for j in np.argsort(-strength)[:count]]


def vote_summary(w_out_row):
    pos_d = int(np.argmax(w_out_row))
    neg_d = int(np.argmin(w_out_row))
    return f"+{w_out_row[pos_d]:.1f} for '{pos_d}', {w_out_row[neg_d]:+.1f} vs '{neg_d}'"


def print_neuron_row(net, neuron_ids):
    maps = [ascii_weight_map(net.w_hidden[:, j], crop=4) for j in neuron_ids]
    w = len(maps[0][0])
    titles = "   ".join(f"hidden h{j + 1}".center(w + 2) for j in neuron_ids)
    votes = "   ".join(vote_summary(net.w_out[j]).center(w + 2) for j in neuron_ids)
    border = "   ".join("+" + "-" * w + "+" for _ in neuron_ids)
    print("   " + titles)
    print("   " + votes)
    print("   " + border)
    for r in range(len(maps[0])):
        print("   " + "   ".join(f"|{m[r]}|" for m in maps))
    print("   " + border)


def write_hidden_svg(net, out_path):
    """Save 12 influential hidden-neuron stroke detectors as SVG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    chosen = top_neurons_by_influence(net, 12)
    cols, rows = 6, 2
    px = 4
    tile = 28 * px
    gap_x, gap_y = 20, 44
    left, top = 28, 78
    width = left * 2 + cols * tile + (cols - 1) * gap_x
    height = top + rows * tile + (rows - 1) * gap_y + 48

    parts = []
    for idx, j in enumerate(chosen):
        r_idx, c_idx = divmod(idx, cols)
        ox = left + c_idx * (tile + gap_x)
        oy = top + r_idx * (tile + gap_y)
        w = net.w_hidden[:, j].reshape(28, 28)
        scale = float(np.percentile(np.abs(w), 99)) or 1.0
        pos_digits = [str(d) for d in np.argsort(-net.w_out[j])[:2] if net.w_out[j, d] > 0]
        neg_digits = [str(d) for d in np.argsort(net.w_out[j])[:1] if net.w_out[j, d] < 0]

        parts.append(f'<text class="ptitle" x="{ox + tile / 2}" y="{oy - 19}" text-anchor="middle">h{j + 1}</text>')
        sub_vote = f"for {','.join(pos_digits)} · vs {','.join(neg_digits)}"
        parts.append(f'<text class="pvote" x="{ox + tile / 2}" y="{oy - 6}" text-anchor="middle">{esc(sub_vote)}</text>')
        parts.append(f'<rect class="bg" x="{ox}" y="{oy}" width="{tile}" height="{tile}"/>')

        for r in range(28):
            for c in range(28):
                v = float(np.clip(w[r, c] / scale, -1.0, 1.0))
                if abs(v) < 0.10:
                    continue
                cls = "pos" if v > 0 else "neg"
                parts.append(
                    f'<rect class="{cls}" x="{ox + c * px}" y="{oy + r * px}" '
                    f'width="{px}" height="{px}" fill-opacity="{min(1.0, abs(v)):.2f}"/>'
                )
        parts.append(f'<rect class="frame" x="{ox}" y="{oy}" width="{tile}" height="{tile}"/>')

    parts.append(
        f'<text class="sub" x="{left}" y="{height - 16}">'
        f'Blue = bright ink here EXCITES the hidden neuron · Red = bright ink here SILENCES it</text>'
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Twelve learned hidden-neuron stroke detectors">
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
  .ptitle {{ font-size: 13px; font-weight: 700; fill: var(--ink); }}
  .pvote {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .bg {{ fill: var(--canvas); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .pos {{ fill: var(--pos); }}
  .neg {{ fill: var(--neg); }}
</style>
<text class="title" x="{left}" y="28">{esc("What the hidden neurons taught themselves: 12 stroke & curve detectors")}</text>
<text class="sub" x="{left}" y="47">{esc("Each hidden neuron's 784 input weights reshaped back into a 28×28 picture (sorted by output vote strength).")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=6, help="number of hidden neurons to display")
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/hidden_strokes.svg")
    args = parser.parse_args()

    net = load_or_train()
    chosen = top_neurons_by_influence(net, args.count)

    print("=" * 74)
    print(f" Looking inside: top {len(chosen)} hidden neurons (out of {net.n_hidden})")
    print("=" * 74)
    print(" '#' / '+' = positive weight (ink here turns the neuron ON)")
    print(" '=' / '-' = negative weight (ink here turns the neuron OFF)\n")

    for start in range(0, len(chosen), 3):
        print_neuron_row(net, chosen[start:start + 3])
        print()

    print(" Full outgoing votes for the top 5 hidden neurons (w_out[j, digit]):\n")
    print("   neuron |" + "".join(f"   {d}  " for d in range(10)))
    print("   -------+" + "-" * 60)
    for j in chosen[:5]:
        votes = "".join(f"{net.w_out[j, d]:+6.2f}" for d in range(10))
        print(f"    h{j + 1:<4d} |{votes}")

    print("""
 Notice the difference from `train_baseline.py`:
   Instead of whole digits, hidden neurons look for PARTS — diagonal strokes,
   upper loops, bottom curves, or empty middles — and share those features
   across several digits (e.g. a top-loop detector votes FOR 8 and 9, AGAINST 4).
""")

    if not args.no_svg:
        svg_path = os.path.join(HERE, "docs", "images", "hidden_strokes.svg")
        write_hidden_svg(net, svg_path)
        print(f" Wrote {os.path.relpath(svg_path, HERE)}\n")


if __name__ == "__main__":
    main()
