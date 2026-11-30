"""
The Long-Range Bracket Test: RNN vs LSTM vs Transformer
=======================================================

Lesson 06a's hardest memory test: a sequence starts with `(`, `[` or `{`,
continues with `gap` random letters a-d, and the model must then predict the
matching closer. Nothing in the middle helps, so the model has to remember the
very first character across the whole gap.

- 06a's Elman RNN has to carry it through `gap` multiplications: it fades.
- 06a's LSTM carries it on its additive cell "conveyor belt": it survives.
- A Transformer doesn't carry anything. At the last position it simply
  **looks back** at position 0 with attention, one step no matter how far.

Every model here trains on exactly the same random batches and is scored on the
same 300 test sequences as Lesson 06a (`vanishing_gradient_demo.py`), using 06a's
own generator and models.

    python3 long_range_demo.py                 # gaps 4, 22 and 64
    python3 long_range_demo.py --gaps 8 100    # your own gaps
"""

from __future__ import annotations

import argparse
import os
import time
from html import escape as esc

import numpy as np

import alice_data  # noqa: F401  (puts Lesson 06a on the import path)
from attention_numpy import SHADES
from gpt import TinyGPT, torch
from rnn import CharLSTM, SimpleRNN
from vanishing_gradient_demo import BRACKET_VOCAB, evaluate_bracket_accuracy, make_bracket_batch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_SVG = os.path.join(HERE, "docs", "images", "long_range.svg")


def train_gpt_brackets(gap: int, steps: int, seed: int, batch_size: int = 32, d_model: int = 32, n_heads: int = 2):
    """A 1-layer Transformer trained on 06a's bracket batches (loss on the final character only)."""
    model = TinyGPT(BRACKET_VOCAB.size, d_model=d_model, n_layers=1, n_heads=n_heads, block_size=gap + 1, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    train_rng = np.random.default_rng(seed + 100 + gap)  # the same stream 06a's models train on
    for _ in range(steps):
        Xb, Yb = make_bracket_batch(batch_size, gap=gap, rng=train_rng)
        logits, _ = model(torch.from_numpy(Xb).long())
        loss = torch.nn.functional.cross_entropy(logits[:, -1], torch.from_numpy(Yb[:, -1]).long())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def gpt_accuracy_and_attention(model: TinyGPT, X: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray]:
    """Accuracy on the closer, and the last position's attention (per head) averaged over the test set."""
    logits, _, att = model(torch.from_numpy(X).long(), return_attention=True)
    acc = float((logits[:, -1].argmax(-1).numpy() == Y[:, -1]).mean())
    last_row = att[0][:, :, -1, :].mean(dim=0).numpy()  # (heads, T): where the final character looks
    return acc, last_row


def run(gaps: list[int], steps: int, seed: int, with_rnn: bool = True) -> list[dict]:
    rows = []
    for gap in gaps:
        test_rng = np.random.default_rng(seed + 900 + gap)
        X_test, Y_test = make_bracket_batch(300, gap=gap, rng=test_rng)
        row: dict = {"gap": gap}
        if with_rnn:
            for key, cls, lr in [("rnn", SimpleRNN, 0.012), ("lstm", CharLSTM, 0.015)]:  # 06a's settings
                train_rng = np.random.default_rng(seed + 100 + gap)
                model = cls(BRACKET_VOCAB.size, n_hidden=24, learning_rate=lr, seed=seed)
                for _ in range(steps):
                    Xb, Yb = make_bracket_batch(32, gap=gap, rng=train_rng)
                    model.train_batch(Xb, Yb, optimizer="rmsprop", clip_norm=5.0, last_step_only=True)
                row[f"{key}Acc"] = evaluate_bracket_accuracy(model, X_test, Y_test)
        t0 = time.perf_counter()
        model = train_gpt_brackets(gap, steps, seed)
        acc, last_row = gpt_accuracy_and_attention(model, X_test, Y_test)
        best = int(np.argmax(last_row[:, 0]))  # the head that looks hardest at the opening bracket
        row.update({
            "gptAcc": acc,
            "gptSeconds": time.perf_counter() - t0,
            "gptParams": model.parameter_count,
            "head": best,
            "attnToOpener": float(last_row[best, 0]),
            "attnRow": last_row[best].tolist(),
        })
        rows.append(row)
    return rows


def write_svg(rows: list[dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 780, 330
    bx, by, bw, bh = 56, 70, 300, 200
    series = [("rnnAcc", "Elman RNN (06a)", "rnn"), ("lstmAcc", "LSTM (06a)", "lstm"), ("gptAcc", "Transformer", "gpt")]
    group_w = bw / len(rows)
    bar_w = min(32.0, group_w / 3.3)  # wide enough for the percentage label above each bar
    elems = []
    for tick in [0.0, 0.333, 0.5, 1.0]:
        y = by + (1 - tick) * bh
        elems.append(f'<line class="grid" x1="{bx}" y1="{y:.1f}" x2="{bx + bw}" y2="{y:.1f}"/>')
        elems.append(f'<text class="ax" x="{bx - 6}" y="{y + 3.5:.1f}" text-anchor="end">{tick:.0%}</text>')
    for gi, row in enumerate(rows):
        gx = bx + gi * group_w + (group_w - 3 * bar_w) / 2
        for si, (key, _, cls) in enumerate(series):
            if key not in row:
                continue
            v = row[key]
            x = gx + si * bar_w
            elems.append(f'<rect class="{cls}" x="{x:.1f}" y="{by + (1 - v) * bh:.1f}" width="{bar_w - 3:.1f}" height="{v * bh:.1f}" rx="2"/>')
            elems.append(f'<text class="val" x="{x + (bar_w - 3) / 2:.1f}" y="{by + (1 - v) * bh - 4:.1f}" text-anchor="middle">{v:.0%}</text>')
        elems.append(f'<text class="ax" x="{bx + gi * group_w + group_w / 2:.1f}" y="{by + bh + 18}" text-anchor="middle">gap {row["gap"]}</text>')
    lx = bx
    for _, label, cls in series:
        elems.append(f'<rect class="{cls}" x="{lx}" y="{H - 24}" width="11" height="11" rx="2"/>')
        elems.append(f'<text class="leg" x="{lx + 16}" y="{H - 14.5}">{esc(label)}</text>')
        lx += 120

    # Right: where the last character looks, for the middle gap.
    pick = rows[len(rows) // 2]
    att = np.array(pick["attnRow"])
    rx, ry, rw = 400, 92, 360
    cell = rw / len(att)
    heading = f"Gap {pick['gap']}: where the final character looks (head {pick['head']})"
    share = f"{pick['attnToOpener']:.1%} of its attention goes straight to position 0,"
    elems.append(f'<text class="card-h" x="{rx}" y="{ry - 14}">{esc(heading)}</text>')
    for j, a in enumerate(att):
        elems.append(f'<rect class="heat" x="{rx + j * cell:.1f}" y="{ry}" width="{max(1.0, cell - 1):.1f}" height="44" fill-opacity="{max(0.04, float(a)):.3f}"/>')
    elems.append(f'<text class="mono" x="{rx}" y="{ry + 62}">[ opening bracket</text>')
    elems.append(f'<text class="mono" x="{rx + rw}" y="{ry + 62}" text-anchor="end">last letter ]</text>')
    elems.append(f'<text class="sub2" x="{rx}" y="{ry + 92}">{esc(share)}</text>')
    elems.append(f'<text class="sub2" x="{rx}" y="{ry + 110}">{esc("the only character that decides the answer. No memory has to")}</text>')
    elems.append(f'<text class="sub2" x="{rx}" y="{ry + 128}">{esc("survive the gap: attention reaches back in one step.")}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Bracket-matching accuracy for RNN, LSTM and Transformer across gaps, and the Transformer's attention to the opening bracket">
<style>
  svg {{
    --surface: #fcfcfb; --card: #f6f5f2; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --rnn: #eb6834; --lstm: #2a78d6; --gpt: #1baf7a;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --card: #242422; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --rnn: #d95926; --lstm: #3987e5; --gpt: #199e70;
    }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .sub2 {{ font-size: 12px; fill: var(--ink); }}
  .ax, .leg {{ font-size: 11px; fill: var(--muted); }}
  .val {{ font-size: 9px; font-weight: 600; fill: var(--ink); }}
  .grid {{ stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 4; }}
  .rnn {{ fill: var(--rnn); }} .lstm {{ fill: var(--lstm); }} .gpt {{ fill: var(--gpt); }}
  .heat {{ fill: var(--gpt); }}
  .card-h {{ font-size: 12px; font-weight: 600; fill: var(--ink); }}
  .mono {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
<text class="title" x="24" y="24">{esc("Remembering the opening bracket: recurrence vs attention")}</text>
<text class="sub" x="24" y="43">{esc("Test accuracy predicting the closer after N random letters (guessing = 33%), same data for every model")}</text>
{chr(10).join(elems)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bracket matching across long gaps: RNN vs LSTM vs Transformer.")
    parser.add_argument("--gaps", type=int, nargs="+", default=[4, 22, 64], help="random letters between the brackets")
    parser.add_argument("--steps", type=int, default=550, help="training mini-batches per model (06a's setting)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpt-only", action="store_true", help="skip 06a's RNN and LSTM (faster)")
    parser.add_argument("--no-svg", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    rows = run(args.gaps, args.steps, args.seed, with_rnn=not args.gpt_only)
    print(f"Closing-bracket test: predict ), ] or }} after N random letters (guessing = 33.3%), "
          f"{args.steps} training batches each\n")
    print("   Gap | Elman RNN (06a) | LSTM (06a) | Transformer | attention from last char to the opener")
    print("   ----+-----------------+------------+-------------+---------------------------------------")
    for r in rows:
        rnn = f"{r['rnnAcc']:>14.1%}" if "rnnAcc" in r else f"{'-':>14}"
        lstm = f"{r['lstmAcc']:>9.1%}" if "lstmAcc" in r else f"{'-':>9}"
        print(f"   {r['gap']:>3} | {rnn}  | {lstm}  | {r['gptAcc']:>10.1%}  | {r['attnToOpener']:6.1%} (head {r['head']})")
    print(f"\n   Transformer: 1 layer, 2 heads, d_model 32 ({rows[0]['gptParams']:,} weights at gap {rows[0]['gap']})")

    pick = rows[len(rows) // 2]
    att = np.array(pick["attnRow"])
    print(f"\nWhere the final character looks at gap {pick['gap']} (head {pick['head']}, averaged over 300 test sequences):")
    print("   " + "".join(SHADES[min(9, int(round(a * 9)))] for a in att) + "  <- position 0 is the opening bracket")
    if not args.no_svg:
        write_svg(rows, OUT_SVG)
        print(f"\nWrote {os.path.relpath(OUT_SVG, HERE)}")


if __name__ == "__main__":
    main()
