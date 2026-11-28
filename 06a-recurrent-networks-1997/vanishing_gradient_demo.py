"""
The Vanishing Gradient Lab: Simple RNN (1990) vs LSTM (1997)
============================================================

Why couldn't Jeffrey Elman's 1990 Simple RNN remember facts across long
sentences? In 1991, Sepp Hochreiter proved mathematically that as
Backpropagation Through Time walks backwards across `T` steps, it multiplies the
error signal at every single step by:

    W_hh.T   and   (1 - h[t]^2)      <-- tanh slope, always <= 1.0!

Just like multiplying `0.7 * 0.7 * 0.7 ...` twenty-five times shrinks `1.0` down
to `0.00013`, the error signal from the end of a clause **vanishes** before it
reaches the word or symbol that started the clause!

This script proves three things from scratch:
  1. Analytical BPTT gradients in `rnn.py` match numerical finite differences
     to ~1e-9 for both `SimpleRNN` and `CharLSTM`.
  2. Measuring `||dL_last / dh[t]||` across 25 steps shows `SimpleRNN` losing
     its backward signal exponentially while `CharLSTM`'s additive cell highway
     (`c[t] = f[t] * c[t-1] + i[t] * g[t]`) carries blame cleanly back to `t=0`.
  3. On a synthetic delimiter-closing task (`(filler...)` vs `[filler...]` vs
     `{filler...}`), `SimpleRNN` solves short gaps (`gap=4`) yet collapses near
     random guessing (`33.3%`) at `gap=22`, while `CharLSTM` reaches ~100%.

Usage:
    python3 vanishing_gradient_demo.py
    python3 vanishing_gradient_demo.py --gaps 4 12 22 --steps 600
"""

from __future__ import annotations

import argparse
from html import escape as esc
import os
import numpy as np

from rnn import CharLSTM, CharVocab, SimpleRNN

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_SVG = os.path.join(HERE, "docs", "images", "vanishing_gradients.svg")

OPENERS = ["(", "[", "{"]
CLOSERS = [")", "]", "}"]
FILLERS = ["a", "b", "c", "d"]
BRACKET_VOCAB = CharVocab(OPENERS + CLOSERS + FILLERS)


def make_bracket_batch(
    batch_size: int,
    gap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sequences where `t=0` is `(`, `[`, or `{`, followed by `gap` random
    filler letters `a..d`. Target at the final step is the matching `)`, `]`, `}`.

    Every step `t = 1 .. gap` contains pure random noise, so the ONLY way to
    predict the right closing bracket at `t = gap` is to carry the identity of
    `x[0]` untouched in memory across `gap` steps!
    """
    pair_kind = rng.integers(0, 3, size=batch_size)
    open_ids = np.array([BRACKET_VOCAB.char_to_ix[OPENERS[k]] for k in pair_kind], dtype=np.int64)
    close_ids = np.array([BRACKET_VOCAB.char_to_ix[CLOSERS[k]] for k in pair_kind], dtype=np.int64)
    filler_pool = np.array([BRACKET_VOCAB.char_to_ix[ch] for ch in FILLERS], dtype=np.int64)
    filler_ids = filler_pool[rng.integers(0, len(filler_pool), size=(batch_size, gap))]

    X = np.concatenate([open_ids[:, None], filler_ids], axis=1)  # shape (B, gap + 1)
    # Only the final target matters (`last_step_only=True`), fill dummy 0s earlier
    Y = np.zeros_like(X)
    Y[:, -1] = close_ids
    return X, Y


def verify_bptt_gradients(seed: int = 7, eps: float = 1e-5) -> dict[str, float]:
    """Compare analytical BPTT gradients against central finite differences."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, BRACKET_VOCAB.size, size=(3, 6), dtype=np.int64)
    Y = rng.integers(0, BRACKET_VOCAB.size, size=(3, 6), dtype=np.int64)

    results: dict[str, float] = {}
    for label, model in [
        ("SimpleRNN", SimpleRNN(BRACKET_VOCAB.size, n_hidden=6, seed=seed)),
        ("CharLSTM", CharLSTM(BRACKET_VOCAB.size, n_hidden=5, seed=seed)),
    ]:
        _, grads, _ = model.bptt_batch(X, Y, last_step_only=False)
        max_diff = 0.0
        for param, grad in zip(model.params(), grads):
            flat_p = param.reshape(-1)
            flat_g = grad.reshape(-1)
            # Check up to 25 entries per parameter tensor (covering all tensors)
            indices = np.linspace(0, len(flat_p) - 1, num=min(25, len(flat_p)), dtype=int)
            for idx in indices:
                orig = flat_p[idx]
                flat_p[idx] = orig + eps
                loss_plus, _, _ = model.bptt_batch(X, Y, last_step_only=False)
                flat_p[idx] = orig - eps
                loss_minus, _, _ = model.bptt_batch(X, Y, last_step_only=False)
                flat_p[idx] = orig
                num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                max_diff = max(max_diff, abs(float(flat_g[idx]) - num_grad))
        results[label] = max_diff
    return results


def measure_gradient_horizon(gap: int = 24, n_hidden: int = 32, seed: int = 1) -> dict:
    """Measure backward sensitivity from the final step back to `t = 0`."""
    rng = np.random.default_rng(seed)
    X, Y = make_bracket_batch(batch_size=128, gap=gap, rng=rng)

    rnn = SimpleRNN(BRACKET_VOCAB.size, n_hidden=n_hidden, seed=seed)
    lstm = CharLSTM(BRACKET_VOCAB.size, n_hidden=n_hidden, seed=seed)

    _, _, rnn_info = rnn.bptt_batch(X, Y, last_step_only=True)
    _, _, lstm_info = lstm.bptt_batch(X, Y, last_step_only=True)

    # Normalise by the gradient norm at the final step t = T-1 so both curves
    # start at 1.0 (100% of end-of-sequence error signal) and show retention.
    rnn_raw = rnn_info["step_grad_norms"]
    lstm_cell_raw = lstm_info["cell_grad_norms"]

    rnn_rel = (rnn_raw / max(1e-15, rnn_raw[-1])).tolist()
    lstm_rel = (lstm_cell_raw / max(1e-15, lstm_cell_raw[-1])).tolist()
    return {
        "seqLen": gap + 1,
        "rnnNorms": [round(float(v), 8) for v in rnn_raw],
        "lstmCellNorms": [round(float(v), 8) for v in lstm_cell_raw],
        "rnnRelative": [round(float(v), 8) for v in rnn_rel],
        "lstmRelative": [round(float(v), 8) for v in lstm_rel],
    }


def evaluate_bracket_accuracy(model, X_test: np.ndarray, Y_test: np.ndarray) -> float:
    probs = model.forward_batch(X_test)["probs"][:, -1, :]
    preds = np.argmax(probs, axis=-1)
    return float(np.mean(preds == Y_test[:, -1]))


def run_vanishing_experiment(
    gaps: tuple[int, ...] = (4, 12, 22),
    steps: int = 550,
    n_hidden: int = 24,
    batch_size: int = 32,
    seed: int = 1,
) -> dict:
    """Train SimpleRNN vs CharLSTM across increasing memory gaps."""
    horizon = measure_gradient_horizon(gap=max(gaps), n_hidden=32, seed=seed)
    gap_results = []

    for gap in gaps:
        test_rng = np.random.default_rng(seed + 900 + gap)
        X_test, Y_test = make_bracket_batch(300, gap=gap, rng=test_rng)

        row: dict[str, float | int] = {"gap": int(gap)}
        for key, cls, lr in [
            ("rnn", SimpleRNN, 0.012),
            ("lstm", CharLSTM, 0.015),
        ]:
            train_rng = np.random.default_rng(seed + 100 + gap)
            model = cls(BRACKET_VOCAB.size, n_hidden=n_hidden, learning_rate=lr, seed=seed)
            for _ in range(steps):
                Xb, Yb = make_bracket_batch(batch_size, gap=gap, rng=train_rng)
                model.train_batch(Xb, Yb, optimizer="rmsprop", clip_norm=5.0, last_step_only=True)
            acc = evaluate_bracket_accuracy(model, X_test, Y_test)
            row[f"{key}Acc"] = round(acc, 4)
        gap_results.append(row)

    return {"horizon": horizon, "gaps": gap_results}


def write_vanishing_svg(exp: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 760, 330
    horizon = exp["horizon"]
    rnn_rel = horizon["rnnRelative"]
    lstm_rel = horizon["lstmRelative"]
    T = len(rnn_rel)

    # Left plot: log10 relative backward gradient from step T-1 back to step 0
    l_x, l_y, l_w, l_h = 58, 68, 305, 205
    lo_log, hi_log = -5.0, 0.2

    def sx_l(dist: int) -> float:
        return l_x + (dist / max(1, T - 1)) * l_w

    def sy_l(val: float) -> float:
        lv = max(lo_log, min(hi_log, float(np.log10(max(1e-12, val)))))
        return l_y + (1.0 - (lv - lo_log) / (hi_log - lo_log)) * l_h

    left_elems = []
    for exp_tick, label in [(0, "100%"), (-1, "10%"), (-2, "1%"), (-3, "0.1%"), (-4, "0.01%"), (-5, "0.001%")]:
        gy = l_y + (1.0 - (exp_tick - lo_log) / (hi_log - lo_log)) * l_h
        left_elems.append(f'<line class="grid" x1="{l_x}" y1="{gy:.1f}" x2="{l_x + l_w}" y2="{gy:.1f}"/>')
        left_elems.append(f'<text class="ax" x="{l_x - 6}" y="{gy + 3.5:.1f}" text-anchor="end">{label}</text>')

    for dist_tick in [0, 6, 12, 18, T - 1]:
        gx = sx_l(dist_tick)
        left_elems.append(f'<text class="ax" x="{gx:.1f}" y="{l_y + l_h + 18}" text-anchor="middle">{dist_tick}</text>')

    # Distance backwards from end: d = 0 is t = T-1, d = T-1 is t = 0
    rnn_pts = " ".join(f"{sx_l(d):.1f},{sy_l(rnn_rel[T - 1 - d]):.1f}" for d in range(T))
    lstm_pts = " ".join(f"{sx_l(d):.1f},{sy_l(lstm_rel[T - 1 - d]):.1f}" for d in range(T))
    left_elems.append(f'<polyline fill="none" class="bad-line" points="{rnn_pts}"/>')
    left_elems.append(f'<polyline fill="none" class="good-line" points="{lstm_pts}"/>')

    # Right plot: accuracy vs filler gap
    r_x, r_y, r_w, r_h = 435, 68, 295, 205
    gaps = exp["gaps"]
    group_w = r_w / len(gaps)
    bar_w = 28

    def sy_r(acc: float) -> float:
        return r_y + (1.0 - acc) * r_h

    right_elems = []
    for tick in [0.0, 0.333, 0.5, 0.75, 1.0]:
        gy = sy_r(tick)
        cls = "chance" if abs(tick - 0.333) < 0.01 else "grid"
        lbl = "33% guess" if abs(tick - 0.333) < 0.01 else f"{int(round(tick * 100))}%"
        right_elems.append(f'<line class="{cls}" x1="{r_x}" y1="{gy:.1f}" x2="{r_x + r_w}" y2="{gy:.1f}"/>')
        right_elems.append(f'<text class="ax" x="{r_x - 6}" y="{gy + 3.5:.1f}" text-anchor="end">{lbl}</text>')

    for idx, g in enumerate(gaps):
        cx = r_x + (idx + 0.5) * group_w
        y_rnn = sy_r(g["rnnAcc"])
        y_lstm = sy_r(g["lstmAcc"])
        right_elems.append(
            f'<rect class="bad-bar" x="{cx - bar_w - 3:.1f}" y="{y_rnn:.1f}" width="{bar_w}" height="{max(2.0, r_y + r_h - y_rnn):.1f}" rx="3"/>'
        )
        right_elems.append(
            f'<rect class="good-bar" x="{cx + 3:.1f}" y="{y_lstm:.1f}" width="{bar_w}" height="{max(2.0, r_y + r_h - y_lstm):.1f}" rx="3"/>'
        )
        right_elems.append(
            f'<text class="val" x="{cx - bar_w / 2 - 3:.1f}" y="{y_rnn - 5:.1f}" text-anchor="middle">{g["rnnAcc"] * 100:.0f}%</text>'
        )
        right_elems.append(
            f'<text class="val" x="{cx + bar_w / 2 + 3:.1f}" y="{y_lstm - 5:.1f}" text-anchor="middle">{g["lstmAcc"] * 100:.0f}%</text>'
        )
        right_elems.append(
            f'<text class="ax" x="{cx:.1f}" y="{r_y + r_h + 18}" text-anchor="middle">gap {g["gap"]}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Vanishing gradient comparison between Simple RNN and LSTM across sequence length">
<style>
  svg {{
    --surface: #fcfcfb; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --good: #2a78d6; --bad: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --good: #3987e5; --bad: #e66767;
    }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .panel-h {{ font-size: 12.5px; font-weight: 600; fill: var(--ink); }}
  .ax {{ font-size: 11px; fill: var(--muted); }}
  .val {{ font-size: 10.5px; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grid {{ stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 4; }}
  .chance {{ stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; opacity: 0.7; }}
  .good-line {{ stroke: var(--good); stroke-width: 2.5; }}
  .bad-line {{ stroke: var(--bad); stroke-width: 2.5; stroke-dasharray: 5 3; }}
  .good-bar {{ fill: var(--good); }}
  .bad-bar {{ fill: var(--bad); }}
</style>
<text class="title" x="24" y="24">{esc("Why Elman RNNs forget long context — and how LSTM's cell conveyor belt fixes it")}</text>
<text class="sub" x="24" y="42">{esc("Red = Simple RNN (1990, repeated tanh * W_hh)   ·   Blue = LSTM (1997, additive cell highway c[t] = f*c[t-1] + i*g)")}</text>

<text class="panel-h" x="{l_x}" y="58">{esc("1. Backward gradient surviving N steps earlier")}</text>
{chr(10).join(left_elems)}
<text class="ax" x="{l_x + l_w / 2:.1f}" y="{H - 12}" text-anchor="middle">Steps backwards in time from prediction</text>

<text class="panel-h" x="{r_x}" y="58">{esc("2. Closing-bracket accuracy ([a..d] -> ])")}</text>
{chr(10).join(right_elems)}
<text class="ax" x="{r_x + r_w / 2:.1f}" y="{H - 12}" text-anchor="middle">Noise characters between opener and closer</text>
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description="Compare SimpleRNN and CharLSTM on vanishing gradients.")
    parser.add_argument("--gaps", type=int, nargs="+", default=[4, 12, 22], help="Filler lengths to test")
    parser.add_argument("--steps", type=int, default=550, help="Training mini-batches per gap")
    parser.add_argument("--hidden", type=int, default=24, help="Hidden state size")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument("--no-svg", action="store_true", help="Skip writing SVG figure")
    args = parser.parse_args()

    print("1. Numerical finite-difference check of analytical BPTT:")
    diffs = verify_bptt_gradients(seed=7)
    for name, diff in diffs.items():
        status = "OK" if diff < 1e-7 else "MISMATCH"
        print(f"   {name:<10} max |analytical - numerical| = {diff:.2e}  [{status}]")

    exp = run_vanishing_experiment(
        gaps=tuple(args.gaps),
        steps=args.steps,
        n_hidden=args.hidden,
        seed=args.seed,
    )
    horizon = exp["horizon"]
    T = horizon["seqLen"]
    print(f"\n2. Backward gradient survival across {T - 1} steps (normalised to final step = 1.0000):")
    print("   Steps back |  SimpleRNN ||dh||   |  CharLSTM ||dc||    |  Visual (LSTM vs RNN)")
    print("   -----------+---------------------+---------------------+------------------------------")
    for dist in [0, 2, 4, 8, 12, 16, 20, T - 1]:
        if dist >= T:
            continue
        r_v = horizon["rnnRelative"][T - 1 - dist]
        l_v = horizon["lstmRelative"][T - 1 - dist]
        r_bars = "#" * max(0, int(round(min(1.0, r_v) * 12)))
        l_bars = "=" * max(0, int(round(min(1.0, l_v) * 12)))
        print(f"   {dist:>10d} |  {r_v:>16.6f}   |  {l_v:>16.6f}   |  LSTM [{l_bars:<12}] RNN [{r_bars:<12}]")

    print(f"\n3. Closing-delimiter memory test (`(a..d)` -> `)`, random guess = 33.3%):")
    print("   Gap chars  |  SimpleRNN test acc |  CharLSTM test acc")
    print("   -----------+---------------------+--------------------")
    for row in exp["gaps"]:
        print(f"   {row['gap']:>9d}  |  {row['rnnAcc'] * 100:>16.1f}%  |  {row['lstmAcc'] * 100:>15.1f}%")

    if not args.no_svg:
        write_vanishing_svg(exp, OUT_SVG)
        print(f"\nWrote {OUT_SVG}")


if __name__ == "__main__":
    main()
