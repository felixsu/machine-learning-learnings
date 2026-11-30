"""
Look Inside the Tiny GPT: What Does Each Attention Head Look At?
================================================================

Every head in every layer produces a table of attention weights: for each
character (row), how much it looks at each earlier character (column). Nobody
told the heads what to look for. Training on *Alice* alone makes them
specialise, much as Lesson 05's CNN filters turned into edge detectors.

This script loads `data/alice_gpt.pt` and

1. summarises every head over the unseen test text: how far back it looks on
   average, and how much it focuses on the character itself, the previous
   character, or the last space (the start of the current word);
2. draws one head's attention on a prompt as an ASCII heatmap
   (' ' = ignored ... '@' = all attention);
3. writes docs/images/attention_heads.svg with every head on the prompt.

    python3 inspect_attention.py
    python3 inspect_attention.py --layer 1 --head 2 --prompt "'Off with her head!' the Queen shouted."
"""

from __future__ import annotations

import argparse
import os
from html import escape as esc

import numpy as np

from alice_data import evaluation_windows, load_alice_splits
from attention_numpy import SHADES
from gpt import DEFAULT_CKPT, load_checkpoint, torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_SVG = os.path.join(HERE, "docs", "images", "attention_heads.svg")
DEFAULT_PROMPT = "'Off with her head!' the Queen shouted."


@torch.no_grad()
def attention_maps(model, vocab, text: str) -> np.ndarray:
    """(layers, heads, T, T) attention weights for one text."""
    ids = torch.from_numpy(vocab.encode(text)[None, : model.block_size]).long()
    _, _, att = model(ids, return_attention=True)
    return np.stack([a[0].numpy() for a in att])


@torch.no_grad()
def head_profiles(model, test_ids: np.ndarray, vocab) -> list[dict]:
    """How every head behaves on average over the 160 unseen test windows."""
    X, _ = evaluation_windows(test_ids, seq_len=min(40, model.block_size))
    _, _, att = model(torch.from_numpy(X).long(), return_attention=True)
    space = vocab.char_to_ix[" "]
    T = X.shape[1]
    offsets = np.arange(T)[:, None] - np.arange(T)[None, :]  # how many characters back
    # For each query position: where was the most recent space at or before it?
    last_space = np.full(X.shape, -1)
    for b in range(X.shape[0]):
        pos = -1
        for t in range(T):
            if X[b, t] == space:
                pos = t
            last_space[b, t] = pos
    rows = []
    for layer, a in enumerate(att):
        a = a.numpy()  # (B, H, T, T)
        for head in range(a.shape[1]):
            w = a[:, head, 4:, :]  # skip the first few positions, which have almost nothing to look at
            dist = float((w * offsets[None, 4:, :]).sum(-1).mean())
            self_share = float(np.mean([w[:, i, i + 4] for i in range(T - 4)]))
            prev_share = float(np.mean([w[:, i, i + 3] for i in range(T - 4)]))
            ls = last_space[:, 4:]
            space_share = float(np.mean(np.where(ls >= 0, np.take_along_axis(w, np.maximum(ls, 0)[..., None], -1)[..., 0], np.nan)[ls >= 0]))
            rows.append({"layer": layer, "head": head, "meanDistance": dist, "self": self_share,
                         "previous": prev_share, "lastSpace": space_share})
    return rows


def describe(p: dict) -> str:
    best = max(("the previous character", p["previous"]), ("itself", p["self"]),
               ("the start of the word (last space)", p["lastSpace"]), key=lambda kv: kv[1])
    if p["meanDistance"] > 6 and best[1] < 0.3:
        return f"looks far back ({p['meanDistance']:.1f} chars on average)"
    return f"mostly {best[0]} ({best[1]:.0%})"


def short_label(p: dict) -> str:
    """A caption short enough for a small panel."""
    if p["meanDistance"] > 6 and max(p["previous"], p["self"], p["lastSpace"]) < 0.3:
        return f"far back: {p['meanDistance']:.1f} chars on average"
    return f"previous char {p['previous']:.0%}, itself {p['self']:.0%}"


def ascii_map(weights: np.ndarray, text: str) -> str:
    chars = ["·" if c == " " else c for c in text]
    lines = ["      " + "".join(chars)]
    for i, c in enumerate(chars):
        lines.append(f"   {c} |" + "".join(SHADES[min(9, int(round(v * 9)))] for v in weights[i, : i + 1]))
    return "\n".join(lines)


def write_svg(att: np.ndarray, text: str, profiles: list[dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    L, Hh, T, _ = att.shape
    cell = 4.8
    pw = T * cell
    gap_x, gap_y = 30, 62
    top = 100
    W = int(24 + Hh * (pw + gap_x))
    H = int(top + L * (pw + gap_y) - gap_y + 20)
    elems = []
    for layer in range(L):
        for head in range(Hh):
            ox = 24 + head * (pw + gap_x)
            oy = top + layer * (pw + gap_y)
            prof = next(p for p in profiles if p["layer"] == layer and p["head"] == head)
            elems.append(f'<text class="ph" x="{ox}" y="{oy - 22}">Layer {layer} · head {head}</text>')
            elems.append(f'<text class="pd" x="{ox}" y="{oy - 9}">{esc(short_label(prof))}</text>')
            elems.append(f'<rect class="box" x="{ox}" y="{oy}" width="{pw:.1f}" height="{pw:.1f}"/>')
            for i in range(T):
                for j in range(i + 1):
                    v = float(att[layer, head, i, j])
                    if v > 0.02:
                        elems.append(f'<rect class="cell" x="{ox + j * cell:.1f}" y="{oy + i * cell:.1f}" '
                                     f'width="{cell:.1f}" height="{cell:.1f}" fill-opacity="{min(1.0, v):.2f}"/>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Attention weights of every head of the tiny GPT on a Wonderland sentence">
<style>
  svg {{
    --surface: #fcfcfb; --card: #f6f5f2; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e; --heat: #2a78d6;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{ --surface: #1a1a19; --card: #242422; --border: #353532; --ink: #f0efec; --muted: #c3c2b7; --heat: #5aa2f0; }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .ph {{ font-size: 12px; font-weight: 600; fill: var(--ink); }}
  .pd {{ font-size: 10.5px; fill: var(--muted); }}
  .box {{ fill: var(--card); stroke: var(--border); stroke-width: 1; }}
  .cell {{ fill: var(--heat); }}
</style>
<text class="title" x="24" y="24">{esc("Every attention head on: " + text)}</text>
<text class="sub" x="24" y="42">{esc("Row = the character doing the looking, column = the earlier character it looks at. Darker = more attention.")}</text>
{chr(10).join(elems)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the attention heads of the trained tiny GPT.")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="text to inspect (up to block_size characters)")
    parser.add_argument("--layer", type=int, default=None, help="layer to draw (default: the head that looks furthest back)")
    parser.add_argument("--head", type=int, default=None, help="head to draw")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-svg", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    if not os.path.isfile(args.checkpoint):
        raise SystemExit("No trained model yet. Run `python3 train_gpt.py` first.")
    model, vocab, _ = load_checkpoint(args.checkpoint)
    _, _, _, test_ids = load_alice_splits()
    profiles = head_profiles(model, test_ids, vocab)

    print("What each head does on the unseen test text (averaged over 160 windows of 40 characters):\n")
    print("   Layer Head | looks back | itself | previous char | last space | in short")
    print("   -----------+------------+--------+---------------+------------+-----------------------------------")
    for p in profiles:
        print(f"   {p['layer']:>5} {p['head']:>4} | {p['meanDistance']:>6.1f} ch  | {p['self']:>5.0%}  | "
              f"{p['previous']:>12.0%}  | {p['lastSpace']:>9.0%}  | {describe(p)}")

    text = args.prompt[: model.block_size]
    att = attention_maps(model, vocab, text)
    if args.layer is None or args.head is None:
        far = max(profiles, key=lambda p: p["meanDistance"])
        layer, head = far["layer"], far["head"]
    else:
        layer, head = args.layer, args.head
    print(f"\nLayer {layer}, head {head} on the prompt (row = character looking, '·' = space):\n")
    print(ascii_map(att[layer, head], text))
    if not args.no_svg:
        write_svg(att, text, profiles, OUT_SVG)
        print(f"\nWrote {os.path.relpath(OUT_SVG, HERE)}")


if __name__ == "__main__":
    main()
