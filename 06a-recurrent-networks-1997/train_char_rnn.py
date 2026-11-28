"""
Train a Character-Level RNN or LSTM on *Alice's Adventures in Wonderland*
=========================================================================

Reads `data/alice.txt` one character at a time, predicts the probability of the
very next character with softmax, and updates recurrent weights via
Backpropagation Through Time (BPTT).

Watch gibberish (`xK!q9...`) evolve into spaces, short words (`the`, `and`),
quotation marks, and unmistakable Wonderland dialogue!

Usage:
    python3 train_char_rnn.py                  # train 64-unit LSTM + save checkpoint
    python3 train_char_rnn.py --trace          # worked 4-char BPTT trace ("Alic" -> "lice")
    python3 train_char_rnn.py --model rnn      # train 1990 Elman SimpleRNN instead
    python3 train_char_rnn.py --compare        # train both RNN & LSTM and compare quote memory
"""

from __future__ import annotations

import argparse
from html import escape as esc
import os
import numpy as np

from download_alice import DEFAULT_OUT as ALICE_PATH, ensure_alice
from rnn import (
    CharLSTM,
    CharVocab,
    SimpleRNN,
    bits_per_char,
    sample_subsequences,
    sequence_cross_entropy,
)

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRESSION_SVG = os.path.join(HERE, "docs", "images", "alice_progression.svg")
GATE_SVG = os.path.join(HERE, "docs", "images", "lstm_gate_heatmap.svg")
DEFAULT_CKPT = os.path.join(HERE, "data", "alice_lstm.npz")


def load_alice_splits(path: str = ALICE_PATH) -> tuple[str, CharVocab, np.ndarray, np.ndarray]:
    ensure_alice(path, quiet=True)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    vocab = CharVocab.from_text(text)
    all_ids = vocab.encode(text)
    split = int(len(all_ids) * 0.90)
    return text, vocab, all_ids[:split], all_ids[split:]


def evaluate_corpus_loss(model, eval_ids: np.ndarray, seq_len: int = 40, batch_size: int = 64) -> float:
    n_seq = min(160, (len(eval_ids) - 1) // seq_len)
    starts = np.arange(n_seq) * seq_len
    X = np.stack([eval_ids[s : s + seq_len] for s in starts])
    Y = np.stack([eval_ids[s + 1 : s + seq_len + 1] for s in starts])
    losses = []
    for i in range(0, len(X), batch_size):
        probs = model.forward_batch(X[i : i + batch_size])["probs"]
        losses.append(sequence_cross_entropy(probs, Y[i : i + batch_size]) * len(probs))
    return float(sum(losses) / len(X))


def inside_quote_mask(text: str) -> np.ndarray:
    """+1 for characters inside '...' dialogue or (...) brackets, -1 outside.

    Resets unclosed quotes at double-newline paragraph breaks (Victorian prose
    starts continued multi-paragraph speeches with a fresh opening quote).
    """
    mask = np.zeros(len(text), dtype=np.float64)
    in_q = False
    depth = 0
    for idx, ch in enumerate(text):
        if idx > 0 and ch == "\n" and text[idx - 1] == "\n":
            in_q = False
            depth = 0
        prev_a = idx > 0 and text[idx - 1].isalpha()
        next_a = idx + 1 < len(text) and text[idx + 1].isalpha()
        if ch == "'" and not (prev_a and next_a):
            in_q = not in_q
        elif ch == "(":
            depth += 1
        mask[idx] = 1.0 if (in_q or depth > 0) else -1.0
        if ch == ")" and depth > 0:
            depth -= 1
    return mask


def build_worked_step(vocab: CharVocab, word: str = "Alice", n_hidden: int = 16, lr: float = 0.5, seed: int = 1) -> dict:
    """Exact numbers for 1 unrolled BPTT step on `'Alic' -> 'lice'`."""
    ids = vocab.encode(word)
    x_ids = ids[:-1]
    y_ids = ids[1:]

    rnn = SimpleRNN(vocab.size, n_hidden=n_hidden, learning_rate=lr, seed=seed)
    loss_before, grads, cache = rnn.bptt_batch(x_ids[None, :], y_ids[None, :])
    probs_before = cache["probs"][0]   # (4, V)
    h_vals = cache["h"][0]             # (4, H)
    grad_norms = cache["step_grad_norms"]

    rnn.apply_gradients(grads, optimizer="sgd", clip_norm=0.0)
    after = rnn.forward_batch(x_ids[None, :])
    loss_after = sequence_cross_entropy(after["probs"], y_ids[None, :])
    probs_after = after["probs"][0]

    lstm = CharLSTM(vocab.size, n_hidden=n_hidden, learning_rate=lr, seed=seed)
    lstm_loss_before, lstm_grads, lstm_cache = lstm.bptt_batch(x_ids[None, :], y_ids[None, :])
    lstm.apply_gradients(lstm_grads, optimizer="sgd", clip_norm=0.0)
    lstm_loss_after = sequence_cross_entropy(lstm.forward_batch(x_ids[None, :])["probs"], y_ids[None, :])

    steps = []
    for t in range(len(x_ids)):
        in_ch = vocab.ix_to_char[int(x_ids[t])]
        tg_ch = vocab.ix_to_char[int(y_ids[t])]
        p_b = float(probs_before[t, y_ids[t]])
        p_a = float(probs_after[t, y_ids[t]])
        top_ix = int(np.argmax(probs_before[t]))
        steps.append({
            "t": t,
            "inputChar": in_ch,
            "targetChar": tg_ch,
            "hPreview": [round(float(v), 4) for v in h_vals[t, :4]],
            "topPredChar": vocab.ix_to_char[top_ix],
            "topPredProb": round(float(probs_before[t, top_ix]), 4),
            "targetProbBefore": round(p_b, 4),
            "targetProbAfter": round(p_a, 4),
            "stepLossBefore": round(float(-np.log(max(1e-12, p_b))), 4),
            "blameTarget": round(float(p_b - 1.0), 4),
            "dhNorm": round(float(grad_norms[t]), 4),
            "lstmForgetMean": round(float(np.mean(lstm_cache["f"][0, t])), 4),
            "lstmInputMean": round(float(np.mean(lstm_cache["i"][0, t])), 4),
            "lstmCellPreview": [round(float(v), 4) for v in lstm_cache["c"][0, t, :3]],
        })

    return {
        "word": word,
        "vocabSize": vocab.size,
        "hidden": n_hidden,
        "lr": lr,
        "rnnLossBefore": round(loss_before, 4),
        "rnnLossAfter": round(loss_after, 4),
        "lstmLossBefore": round(lstm_loss_before, 4),
        "lstmLossAfter": round(lstm_loss_after, 4),
        "steps": steps,
    }


def print_worked_trace(ws: dict) -> None:
    print(f"Worked 4-step unrolled sequence on {ws['word']!r} (vocab V={ws['vocabSize']}, hidden H={ws['hidden']}, SGD lr={ws['lr']}):")
    print(f"Inputs  x[0..3] = {[s['inputChar'] for s in ws['steps']]}")
    print(f"Targets y[0..3] = {[s['targetChar'] for s in ws['steps']]}\n")
    print("  t | x->y  | h[t][:3] (tanh memory)    | p(true) -> after | -log p | blame(y) | ||dL/dh[t]||")
    print(" ---+-------+---------------------------+------------------+--------+----------+-------------")
    for s in ws["steps"]:
        hp = ", ".join(f"{v:+.3f}" for v in s["hPreview"][:3])
        print(
            f"  {s['t']} | {s['inputChar']!r}->{s['targetChar']!r} | [{hp}] | "
            f"{s['targetProbBefore']:.4f} -> {s['targetProbAfter']:.4f} | "
            f"{s['stepLossBefore']:.4f} | {s['blameTarget']:+.4f}  | {s['dhNorm']:.4f}"
        )
    print(
        f"\nSequence average cross-entropy loss (SimpleRNN): {ws['rnnLossBefore']:.4f} -> {ws['rnnLossAfter']:.4f} "
        f"(random guess = ln({ws['vocabSize']}) = {np.log(ws['vocabSize']):.4f})"
    )
    print(
        f"Same 4-char window with CharLSTM (forget bias +2.0 -> mean f[t] ~ {ws['steps'][0]['lstmForgetMean']:.4f}): "
        f"loss {ws['lstmLossBefore']:.4f} -> {ws['lstmLossAfter']:.4f}"
    )


QUOTE_PROBE = "'Oh dear! Oh dear!' said Alice (looking at her watch)."


def find_quote_cell(lstm: CharLSTM, vocab: CharVocab, search_text: str) -> tuple[int, float, str, dict]:
    """Find the LSTM cell whose exposed memory tanh(c[t]) best tracks "inside a quote".

    Searches over `search_text` (several thousand real characters of the book),
    then returns the winning cell, its correlation, and a trace on QUOTE_PROBE.
    """
    ids = vocab.encode(search_text)
    tc = np.tanh(lstm.forward_trace(ids)["c"])            # (T, H)
    mask = inside_quote_mask(vocab.decode(ids))
    m = mask - mask.mean()
    cols = tc - tc.mean(axis=0, keepdims=True)
    corr = (cols.T @ m) / (np.linalg.norm(cols, axis=0) * np.linalg.norm(m) + 1e-12)
    best_u = int(np.argmax(np.abs(corr)))
    probe_ids = vocab.encode(QUOTE_PROBE)
    return best_u, float(corr[best_u]), vocab.decode(probe_ids), lstm.forward_trace(probe_ids)


def write_progression_svg(history: list[dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 780, 360
    lx, ly, lw, lh = 56, 66, 300, 240

    max_step = max(1, history[-1]["step"])
    losses = [h["trainLoss"] for h in history] + [h["testLoss"] for h in history]
    y_lo, y_hi = min(1.2, min(losses) - 0.1), max(4.3, max(losses) + 0.1)

    def sx(step: int) -> float:
        return lx + (step / max_step) * lw

    def sy(val: float) -> float:
        return ly + (1.0 - (val - y_lo) / (y_hi - y_lo)) * lh

    chart_elems = []
    for tick in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        if y_lo <= tick <= y_hi:
            gy = sy(tick)
            chart_elems.append(f'<line class="grid" x1="{lx}" y1="{gy:.1f}" x2="{lx + lw}" y2="{gy:.1f}"/>')
            chart_elems.append(f'<text class="ax" x="{lx - 6}" y="{gy + 3.5:.1f}" text-anchor="end">{tick:.1f}</text>')

    for frac in [0.0, 0.5, 1.0]:
        st = int(round(frac * max_step))
        chart_elems.append(f'<text class="ax" x="{sx(st):.1f}" y="{ly + lh + 18}" text-anchor="middle">{st}</text>')

    tr_pts = " ".join(f"{sx(h['step']):.1f},{sy(h['trainLoss']):.1f}" for h in history)
    te_pts = " ".join(f"{sx(h['step']):.1f},{sy(h['testLoss']):.1f}" for h in history)
    chart_elems.append(f'<polyline fill="none" class="tr-line" points="{tr_pts}"/>')
    chart_elems.append(f'<polyline fill="none" class="te-line" points="{te_pts}"/>')

    # Pick 4 milestone cards on the right
    picks = [history[0], history[min(2, len(history) - 1)], history[len(history) // 2], history[-1]]
    cards = []
    cy = 60
    for item in picks:
        raw_line = " ".join(item["sample"].replace("\n", " / ").split())
        snippet = raw_line[:56] + ("..." if len(raw_line) > 56 else "")
        cards.append(f'<rect class="card" x="382" y="{cy}" width="376" height="62" rx="6"/>')
        cards.append(
            f'<text class="card-h" x="394" y="{cy + 20}">Step {item["step"]} · test loss {item["testLoss"]:.2f} ({bits_per_char(item["testLoss"]):.2f} bits/char)</text>'
        )
        cards.append(f'<text class="mono" x="394" y="{cy + 43}">{esc(snippet)}</text>')
        cy += 70

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="CharLSTM training loss and evolving generated text on Alice in Wonderland">
<style>
  svg {{
    --surface: #fcfcfb; --card: #f6f5f2; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --tr: #2a78d6; --te: #eb6834;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --card: #242422; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --tr: #3987e5; --te: #d95926;
    }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .ax {{ font-size: 11px; fill: var(--muted); }}
  .grid {{ stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 4; }}
  .tr-line {{ stroke: var(--tr); stroke-width: 2.4; }}
  .te-line {{ stroke: var(--te); stroke-width: 2.2; stroke-dasharray: 5 3; }}
  .card {{ fill: var(--card); stroke: var(--border); stroke-width: 1; }}
  .card-h {{ font-size: 11.5px; font-weight: 600; fill: var(--muted); }}
  .mono {{ font-size: 11.5px; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
<text class="title" x="24" y="24">{esc("From random noise to Wonderland prose: 64-unit CharLSTM on alice.txt")}</text>
<text class="sub" x="24" y="43">{esc("Blue = train cross-entropy (nats/char)   ·   Orange dashed = unseen Chapter XII test loss")}</text>
{chr(10).join(chart_elems)}
<text class="ax" x="{lx + lw / 2:.1f}" y="{H - 14}" text-anchor="middle">Mini-batch training steps</text>
{chr(10).join(cards)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def write_gate_svg(unit: int, corr: float, probe_text: str, trace_dict: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    chars = list(probe_text)
    raw_c = trace_dict["c"][:, unit]
    # Center around midpoint so the inside-vs-outside quote shift shows as blue vs red
    c_vals = raw_c - 0.5 * (float(np.min(raw_c)) + float(np.max(raw_c)))
    f_vals = trace_dict["f"][:, unit]
    i_vals = trace_dict["i"][:, unit]
    max_c = max(0.15, float(np.max(np.abs(c_vals))))

    cols = len(chars)
    cell_w = 13.0
    pad_l = 96
    W = int(pad_l + cols * cell_w + 24)
    H = 195

    elems = []
    rows = [
        ("Cell c[t]", c_vals, "signed", 72),
        ("Forget f[t]", f_vals, "unit", 112),
        ("Input i[t]", i_vals, "unit", 148),
    ]
    for label, arr, mode, ry in rows:
        elems.append(f'<text class="rlbl" x="{pad_l - 8}" y="{ry + 16}" text-anchor="end">{esc(label)}</text>')
        for t, ch in enumerate(chars):
            x = pad_l + t * cell_w
            v = float(arr[t])
            if mode == "signed":
                op = min(0.88, abs(v) / max_c)
                cls = "pos" if v >= 0 else "neg"
            else:
                op = min(0.90, max(0.05, v))
                cls = "gate"
            elems.append(
                f'<rect class="{cls}" x="{x:.1f}" y="{ry}" width="{cell_w - 1.5:.1f}" height="24" rx="2" fill-opacity="{op:.2f}"/>'
            )
            if ry == 72:
                disp = "·" if ch == " " else ch
                elems.append(
                    f'<text class="ch" x="{x + (cell_w - 1.5) / 2:.1f}" y="{ry - 6}" text-anchor="middle">{esc(disp)}</text>'
                )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="LSTM cell memory and gate activations across a quoted Alice sentence">
<style>
  svg {{
    --surface: #fcfcfb; --ink: #0b0b0b; --muted: #52514e;
    --pos: #2a78d6; --neg: #e34948; --gate: #1baf7a;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --ink: #f0efec; --muted: #c3c2b7;
      --pos: #3987e5; --neg: #e66767; --gate: #199e70;
    }}
  }}
  .title {{ font-size: 14.5px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 11.5px; fill: var(--muted); }}
  .rlbl {{ font-size: 11.5px; font-weight: 600; fill: var(--muted); }}
  .ch {{ font-size: 11px; font-weight: 600; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .pos {{ fill: var(--pos); }}
  .neg {{ fill: var(--neg); }}
  .gate {{ fill: var(--gate); }}
</style>
<text class="title" x="18" y="23">{esc(f"Inside learned LSTM cell #{unit} (quote correlation |r| = {abs(corr):.2f}): memory flips across quotes & brackets")}</text>
<text class="sub" x="18" y="41">{esc("Blue / Red = cell state shift Δc[t] above/below baseline   ·   Green intensity = gate openness (0..1)")}</text>
{chr(10).join(elems)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def train_model(
    arch: str,
    vocab: CharVocab,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    hidden: int = 64,
    seq_len: int = 40,
    batch_size: int = 32,
    steps: int = 1500,
    lr: float | None = None,
    seed: int = 1,
    report_every: int = 250,
    quiet: bool = False,
) -> tuple[SimpleRNN | CharLSTM, list[dict]]:
    eff_lr = lr if lr is not None else (0.008 if arch == "lstm" else 0.005)
    model = (
        CharLSTM(vocab.size, n_hidden=hidden, learning_rate=eff_lr, seed=seed)
        if arch == "lstm"
        else SimpleRNN(vocab.size, n_hidden=hidden, learning_rate=eff_lr, seed=seed)
    )
    rng = np.random.default_rng(seed)
    history: list[dict] = []

    def record(step_num: int, running_loss: float | None):
        te_loss = evaluate_corpus_loss(model, test_ids, seq_len=seq_len)
        tr_loss = running_loss if running_loss is not None else evaluate_corpus_loss(model, train_ids[:20000], seq_len=seq_len)
        sample = model.sample(vocab, seed_text="Alice ", length=140, temperature=0.75, seed=seed + step_num)
        snap = {
            "step": step_num,
            "trainLoss": round(float(tr_loss), 4),
            "testLoss": round(float(te_loss), 4),
            "bpc": round(bits_per_char(te_loss), 4),
            "sample": sample,
        }
        history.append(snap)
        if not quiet:
            one_line = " ".join(sample.replace("\n", " / ").split())[:72]
            print(
                f"Step {step_num:>4d}/{steps} | train {tr_loss:.4f} | test {te_loss:.4f} "
                f"({bits_per_char(te_loss):.2f} bpc) | sample: {one_line}"
            )

    record(0, None)
    running = 0.0
    count = 0
    for step in range(1, steps + 1):
        Xb, Yb = sample_subsequences(train_ids, batch_size=batch_size, seq_len=seq_len, rng=rng)
        info = model.train_batch(Xb, Yb, optimizer="rmsprop", clip_norm=5.0)
        running += info["loss"]
        count += 1
        if step in (150,) or step % report_every == 0 or step == steps:
            record(step, running / max(1, count))
            running = 0.0
            count = 0

    return model, history


def main():
    parser = argparse.ArgumentParser(description="Train character-level RNN/LSTM on Alice in Wonderland.")
    parser.add_argument("--model", choices=["lstm", "rnn"], default="lstm", help="Architecture (default: lstm)")
    parser.add_argument("--compare", action="store_true", help="Train both SimpleRNN and CharLSTM to compare")
    parser.add_argument("--hidden", type=int, default=64, help="Hidden units (default: 64)")
    parser.add_argument("--seq-len", type=int, default=40, help="Unrolled sequence length (default: 40)")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (default: 32)")
    parser.add_argument("--steps", type=int, default=1500, help="Training mini-batches (default: 1500)")
    parser.add_argument("--lr", type=float, default=None, help="RMSProp learning rate")
    parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1)")
    parser.add_argument("--trace", action="store_true", help="Print worked 4-char BPTT trace and exit")
    parser.add_argument("--no-svg", action="store_true", help="Skip writing SVG figures")
    args = parser.parse_args()

    text, vocab, train_ids, test_ids = load_alice_splits()
    if args.trace:
        ws = build_worked_step(vocab, word="Alice", n_hidden=16, lr=0.5, seed=args.seed)
        print_worked_trace(ws)
        return

    print(
        f"Loaded Alice's Adventures in Wonderland: {len(text):,} chars, "
        f"vocab V={vocab.size} chars, train={len(train_ids):,}, test={len(test_ids):,}\n"
    )

    if args.compare:
        for arch in ["rnn", "lstm"]:
            print(f"=== Training {arch.upper()} (hidden={args.hidden}, steps={args.steps}) ===")
            m, hist = train_model(
                arch,
                vocab,
                train_ids,
                test_ids,
                hidden=args.hidden,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                steps=args.steps,
                lr=args.lr,
                seed=args.seed,
            )
            perplexity = float(np.exp(hist[-1]["testLoss"]))
            print(
                f"-> {arch.upper()} parameters: {m.parameter_count:,} | final test loss: {hist[-1]['testLoss']:.4f} "
                f"({hist[-1]['bpc']:.2f} bits/char, perplexity {perplexity:.2f})\n"
            )
        return

    print(f"Training {args.model.upper()} ({args.hidden} hidden units, {args.steps} mini-batches of {args.batch_size}x{args.seq_len}):")
    model, history = train_model(
        args.model,
        vocab,
        train_ids,
        test_ids,
        hidden=args.hidden,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        seed=args.seed,
    )
    print(f"\nParameters: {model.parameter_count:,} | Final unseen test loss: {history[-1]['testLoss']:.4f} ({history[-1]['bpc']:.2f} bits/char)")
    print("\n--- Generated Wonderland passage (temperature = 0.75) ---")
    print(model.sample(vocab, seed_text="Alice ", length=280, temperature=0.75, seed=args.seed + 99))

    if args.model == "lstm":
        model.save(DEFAULT_CKPT, vocab)
        print(f"\nSaved checkpoint to {DEFAULT_CKPT}")
        unit, corr, probe_str, tr = find_quote_cell(model, vocab, text[:8000])
        raw_c = tr["c"][:, unit]
        mid = 0.5 * (float(np.min(raw_c)) + float(np.max(raw_c)))
        s_sign = 1.0 if corr >= 0 else -1.0
        c_row = "".join("+" if s_sign * (v - mid) > 0.05 else "-" for v in raw_c)
        print(f"\nQuote/bracket-tracking memory cell #{unit} (|r| = {abs(corr):.2f}) on {probe_str!r}:")
        print(f"  text : {probe_str}")
        print(f"  Δc   : {c_row}")
        if not args.no_svg:
            write_progression_svg(history, PROGRESSION_SVG)
            write_gate_svg(unit, corr, probe_str, tr, GATE_SVG)
            print(f"Wrote {PROGRESSION_SVG} and {GATE_SVG}")


if __name__ == "__main__":
    main()
