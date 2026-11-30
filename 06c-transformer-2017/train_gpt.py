"""
Train a Tiny GPT on *Alice's Adventures in Wonderland*
=====================================================

The same text, the same 71 characters and the same unseen test windows as
Lesson 06a, but a Transformer instead of a recurrent loop. Every 250 steps it
prints the train / test loss and a sample, so you can watch noise turn into
Wonderland prose and compare it with 06a's LSTM (1.6408 nats = 2.37 bits/char).

Usage:
    python3 train_gpt.py              # train the default 2-layer, 4-head GPT + save checkpoint
    python3 train_gpt.py --trace      # autograd worked step: forward shapes, backward, finite-difference check
    python3 train_gpt.py --compare    # vary layers & heads (plus an LSTM-sized model) vs 06a's RNN and LSTM
"""

from __future__ import annotations

import argparse
import os
import time
from html import escape as esc

import numpy as np

from alice_data import LESSON_06A_RESULTS, bits_per_char, evaluation_windows, load_alice_splits, sample_subsequences
from attention_numpy import ascii_heatmap
from gpt import DEFAULT_CKPT, TinyGPT, numpy_parity_check, torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRESSION_SVG = os.path.join(HERE, "docs", "images", "alice_progression.svg")

DEFAULTS = {"d_model": 64, "n_layers": 2, "n_heads": 4, "block_size": 64, "batch_size": 32, "steps": 2000, "lr": 3e-3}


# ---------------------------------------------------------------------- #
# Measuring: the same test windows as Lesson 06a
# ---------------------------------------------------------------------- #


@torch.no_grad()
def evaluate(model: TinyGPT, eval_ids: np.ndarray, seq_len: int = 40) -> float:
    """Average -log p(next char) over Lesson 06a's 160 test windows of 40 characters.

    Like 06a's RNN starting each window from a blank memory, the model only sees
    the window itself. If block_size < 40 the window is read in block-sized pieces.
    """
    model.eval()
    X, Y = evaluation_windows(eval_ids, seq_len=seq_len)
    total, count = 0.0, 0
    for start in range(0, seq_len, model.block_size):
        xb = torch.from_numpy(X[:, start : start + model.block_size]).long()
        yb = torch.from_numpy(Y[:, start : start + model.block_size]).long()
        logits, _ = model(xb)
        logp = torch.log_softmax(logits.double(), dim=-1)
        total += -logp.gather(-1, yb[..., None]).sum().item()
        count += yb.numel()
    model.train()
    return total / count


# ---------------------------------------------------------------------- #
# Training
# ---------------------------------------------------------------------- #


def train_model(
    vocab,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    d_model: int = DEFAULTS["d_model"],
    n_layers: int = DEFAULTS["n_layers"],
    n_heads: int = DEFAULTS["n_heads"],
    block_size: int = DEFAULTS["block_size"],
    pos: str = "learned",
    batch_size: int = DEFAULTS["batch_size"],
    steps: int = DEFAULTS["steps"],
    lr: float = DEFAULTS["lr"],
    seed: int = 1,
    report_steps: list[int] | None = None,
    quiet: bool = False,
    on_record=None,
) -> tuple[TinyGPT, list[dict]]:
    """Train a TinyGPT with AdamW on random `block_size` windows of the training text.

    History is recorded at step 0, step 150, every 250 steps and the last step
    (Lesson 06a's schedule), or at `report_steps` if given. `on_record(model,
    snapshot)` is called after each record (the web app uses it for snapshots).
    """
    model = TinyGPT(vocab.size, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                    block_size=block_size, pos=pos, seed=seed)
    # AdamW: gradient descent where every weight gets its own adaptive step size
    # (RMSProp from Lesson 06a, plus momentum). Same direction, smarter step.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    if report_steps is None:
        report_steps = sorted({0, 150, steps, *range(250, steps + 1, 250)})
    report_steps = sorted({s for s in report_steps if 0 <= s <= steps})
    history: list[dict] = []

    def record(step_num: int, running_loss: float | None) -> None:
        te_loss = evaluate(model, test_ids)
        tr_loss = running_loss if running_loss is not None else evaluate(model, train_ids[:20000])
        sample = model.generate(vocab, "Alice ", length=140, temperature=0.75, seed=seed + step_num)
        snap = {
            "step": step_num,
            "trainLoss": round(float(tr_loss), 4),
            "testLoss": round(float(te_loss), 4),
            "bpc": round(bits_per_char(te_loss), 4),
            "sample": sample,
        }
        history.append(snap)
        if on_record:
            on_record(model, snap)
        if not quiet:
            one_line = " ".join(sample.replace("\n", " / ").split())[:72]
            print(f"Step {step_num:>4d}/{steps} | train {tr_loss:.4f} | test {te_loss:.4f} "
                  f"({bits_per_char(te_loss):.2f} bpc) | sample: {one_line}")

    if 0 in report_steps:
        record(0, None)
    running, count = 0.0, 0
    model.train()
    for step in range(1, steps + 1):
        Xb, Yb = sample_subsequences(train_ids, batch_size=batch_size, seq_len=block_size, rng=rng)
        _, loss = model(torch.from_numpy(Xb).long(), torch.from_numpy(Yb).long())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                                          # <-- all of Lesson 02's backprop, automatically
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # same safety valve as 06a's clip_gradients
        optimizer.step()
        running += loss.item()
        count += 1
        if step in report_steps:
            record(step, running / max(1, count))
            running, count = 0.0, 0
    model.eval()
    return model, history


# ---------------------------------------------------------------------- #
# --trace: autograd is Lesson 02's backpropagation, done for you
# ---------------------------------------------------------------------- #


def build_autograd_step(vocab, text: str = "Alice was", seed: int = 1) -> dict:
    """One forward + backward pass of a tiny float64 GPT on 'Alice wa' -> 'lice was'."""
    ids = vocab.encode(text)
    x = torch.from_numpy(ids[None, :-1]).long()
    y = torch.from_numpy(ids[None, 1:]).long()
    model = TinyGPT(vocab.size, d_model=16, n_layers=1, n_heads=2, block_size=len(ids) - 1, seed=seed).double()
    # GPT starts from tiny weights (std 0.02), where attention is almost flat and its
    # gradients are ~1e-4: too small to measure precisely by nudging. Bigger random
    # starting weights make every gradient large enough to check.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
                m.weight.normal_(0.0, 0.3)

    logits, loss, att = model(x, y, return_attention=True)
    loss_before = loss.item()
    model.zero_grad()
    loss.backward()

    # Finite differences: nudge single weights by +-eps and measure the loss (Lesson 05's check).
    rng = np.random.default_rng(seed)
    eps = 1e-5
    checks = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            flat, gflat = p.view(-1), p.grad.view(-1)
            idxs = rng.choice(flat.numel(), size=min(3, flat.numel()), replace=False)
            worst = 0.0
            for i in idxs:
                old = flat[i].item()
                flat[i] = old + eps
                lp = model(x, y)[1].item()
                flat[i] = old - eps
                lm = model(x, y)[1].item()
                flat[i] = old
                num = (lp - lm) / (2 * eps)
                ana = gflat[i].item()
                worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
            checks.append({"name": name, "shape": list(p.shape), "maxRelError": worst})

        # One plain gradient-descent step (Lesson 02's rule: w = w - lr * slope).
        lr = 0.5
        for p in model.parameters():
            if p.grad is not None:
                p -= lr * p.grad
        loss_after = model(x, y)[1].item()

    # What a freshly initialised GPT (std 0.02) does with its attention: spreads it evenly.
    fresh = TinyGPT(vocab.size, d_model=16, n_layers=1, n_heads=2, block_size=len(ids) - 1, seed=seed).double()
    with torch.no_grad():
        fresh_att = fresh(x, return_attention=True)[2][0][0, 0].numpy().tolist()

    return {
        "input": text[:-1],
        "target": text[1:],
        "shapes": {
            "tokens": list(x.shape),
            "embeddings": [1, x.shape[1], 16],
            "attention": list(att[0].shape),
            "logits": list(logits.shape),
        },
        "parameterCount": model.parameter_count,
        "gradientTensors": len(checks),
        "lossBefore": loss_before,
        "lossAfter": loss_after,
        "randomLoss": float(np.log(vocab.size)),
        "lr": lr,
        "checks": checks,
        "attentionBefore": fresh_att,  # head 0 of an untrained GPT-initialised layer
        "numpyParity": numpy_parity_check(),
    }


def print_autograd_step(vocab) -> None:
    w = build_autograd_step(vocab)
    s = w["shapes"]
    print(f"Autograd worked step: a tiny float64 GPT (1 layer, 2 heads, d_model 16, "
          f"{w['parameterCount']:,} weights, random weights with std 0.3) on '{w['input']}' -> '{w['target']}'\n")
    print("1) Forward pass (we only write this part):")
    print(f"   characters -> token IDs        {tuple(s['tokens'])}")
    print(f"   + embeddings + positions       {tuple(s['embeddings'])}")
    print(f"   attention weights per head     {tuple(s['attention'])}   (batch, heads, query, key)")
    print(f"   logits for every next char     {tuple(s['logits'])}")
    print(f"   loss = {w['lossBefore']:.4f}   (random guessing: ln 71 = {w['randomLoss']:.4f})")
    print("\n2) loss.backward(): PyTorch replays the forward pass in reverse with the chain rule")
    print(f"   and fills .grad for all {w['gradientTensors']} weight tensors. Finite-difference check "
          "(nudge a weight by +-1e-5, re-measure the loss):")
    for c in w["checks"]:
        print(f"   {c['name']:<36} {str(tuple(c['shape'])):<10} max relative error = {c['maxRelError']:.2e}  "
              f"[{'PASS' if c['maxRelError'] < 1e-6 else 'FAIL'}]")
    print(f"\n3) One gradient-descent step, w = w - {w['lr']:g} x w.grad (Lesson 02's rule):")
    print(f"   loss {w['lossBefore']:.4f} -> {w['lossAfter']:.4f}")
    print(f"\n4) Nothing is magic: PyTorch's attention head vs attention_numpy.single_head(): "
          f"max difference = {w['numpyParity']:.1e}")
    chars = list(w["input"])
    print("\n5) A GPT starts from tiny weights (std 0.02), so before training each head spreads its")
    print("   attention evenly over everything it may see (head 0 shown):")
    print("   " + ascii_heatmap(np.array(w["attentionBefore"]), chars, chars).replace("\n", "\n   "))


# ---------------------------------------------------------------------- #
# Picture: loss curve and samples (light & dark)
# ---------------------------------------------------------------------- #


def write_progression_svg(history: list[dict], out_path: str, title: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W, H = 780, 360
    lx, ly, lw, lh = 56, 66, 300, 240
    lstm = LESSON_06A_RESULTS["lstm"]["test_loss"]

    max_step = max(1, history[-1]["step"])
    losses = [h["trainLoss"] for h in history] + [h["testLoss"] for h in history] + [lstm]
    y_lo, y_hi = min(1.2, min(losses) - 0.1), max(4.3, max(losses) + 0.1)

    def sx(step: int) -> float:
        return lx + (step / max_step) * lw

    def sy(val: float) -> float:
        return ly + (1.0 - (val - y_lo) / (y_hi - y_lo)) * lh

    chart = []
    for tick in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        if y_lo <= tick <= y_hi:
            gy = sy(tick)
            chart.append(f'<line class="grid" x1="{lx}" y1="{gy:.1f}" x2="{lx + lw}" y2="{gy:.1f}"/>')
            chart.append(f'<text class="ax" x="{lx - 6}" y="{gy + 3.5:.1f}" text-anchor="end">{tick:.1f}</text>')
    for frac in [0.0, 0.5, 1.0]:
        st = int(round(frac * max_step))
        chart.append(f'<text class="ax" x="{sx(st):.1f}" y="{ly + lh + 18}" text-anchor="middle">{st}</text>')
    ref = sy(lstm)
    chart.append(f'<line class="ref" x1="{lx}" y1="{ref:.1f}" x2="{lx + lw}" y2="{ref:.1f}"/>')
    chart.append(f'<text class="ref-t" x="{lx + lw}" y="{ref - 5:.1f}" text-anchor="end">06a LSTM test {lstm:.2f}</text>')
    tr_pts = " ".join(f"{sx(h['step']):.1f},{sy(h['trainLoss']):.1f}" for h in history)
    te_pts = " ".join(f"{sx(h['step']):.1f},{sy(h['testLoss']):.1f}" for h in history)
    chart.append(f'<polyline fill="none" class="tr-line" points="{tr_pts}"/>')
    chart.append(f'<polyline fill="none" class="te-line" points="{te_pts}"/>')

    picks = [history[0], history[min(2, len(history) - 1)], history[len(history) // 2], history[-1]]
    cards, cy = [], 60
    for item in picks:
        raw = " ".join(item["sample"].replace("\n", " / ").split())
        snippet = raw[:48] + ("..." if len(raw) > 48 else "")  # fits the 376px card in monospace
        cards.append(f'<rect class="card" x="382" y="{cy}" width="376" height="62" rx="6"/>')
        cards.append(f'<text class="card-h" x="394" y="{cy + 20}">Step {item["step"]} · test loss '
                     f'{item["testLoss"]:.2f} ({bits_per_char(item["testLoss"]):.2f} bits/char)</text>')
        cards.append(f'<text class="mono" x="394" y="{cy + 43}">{esc(snippet)}</text>')
        cy += 70

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">
<style>
  svg {{
    --surface: #fcfcfb; --card: #f6f5f2; --border: #dddcd6; --ink: #0b0b0b; --muted: #52514e;
    --tr: #2a78d6; --te: #eb6834; --ref: #1baf7a;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --card: #242422; --border: #353532; --ink: #f0efec; --muted: #c3c2b7;
      --tr: #3987e5; --te: #d95926; --ref: #199e70;
    }}
  }}
  .title {{ font-size: 15px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12px; fill: var(--muted); }}
  .ax {{ font-size: 11px; fill: var(--muted); }}
  .grid {{ stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 4; }}
  .tr-line {{ stroke: var(--tr); stroke-width: 2.4; }}
  .te-line {{ stroke: var(--te); stroke-width: 2.2; stroke-dasharray: 5 3; }}
  .ref {{ stroke: var(--ref); stroke-width: 1.6; stroke-dasharray: 1 3; }}
  .ref-t {{ font-size: 10.5px; font-weight: 600; fill: var(--ref); }}
  .card {{ fill: var(--card); stroke: var(--border); stroke-width: 1; }}
  .card-h {{ font-size: 11.5px; font-weight: 600; fill: var(--muted); }}
  .mono {{ font-size: 11.5px; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
<text class="title" x="24" y="24">{esc(title)}</text>
<text class="sub" x="24" y="43">{esc("Blue = train cross-entropy (nats/char)   ·   Orange dashed = unseen test loss   ·   Green = Lesson 06a's LSTM")}</text>
{chr(10).join(chart)}
<text class="ax" x="{lx + lw / 2:.1f}" y="{H - 14}" text-anchor="middle">Mini-batch training steps</text>
{chr(10).join(cards)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


# ---------------------------------------------------------------------- #
# --compare: layers, heads and size vs Lesson 06a
# ---------------------------------------------------------------------- #

COMPARE_GRID = [
    {"n_layers": 1, "n_heads": 1, "d_model": 64},
    {"n_layers": 1, "n_heads": 4, "d_model": 64},
    {"n_layers": 2, "n_heads": 1, "d_model": 64},
    {"n_layers": 2, "n_heads": 4, "d_model": 64},
    {"n_layers": 1, "n_heads": 4, "d_model": 48},  # about the LSTM's size
]


def run_compare(vocab, train_ids, test_ids, args) -> None:
    print(f"Comparing Transformer shapes ({args.steps} steps each, block {args.block_size}, seed {args.seed})\n")
    rows = []
    for cfg in COMPARE_GRID:
        t0 = time.perf_counter()
        model, hist = train_model(vocab, train_ids, test_ids, block_size=args.block_size, pos=args.pos,
                                  batch_size=args.batch_size, steps=args.steps, lr=args.lr, seed=args.seed,
                                  report_steps=[args.steps], quiet=True, **cfg)
        secs = time.perf_counter() - t0
        te = hist[-1]["testLoss"]
        rows.append((f"GPT {cfg['n_layers']} layer{'s' if cfg['n_layers'] > 1 else ''}, {cfg['n_heads']} head"
                     f"{'s' if cfg['n_heads'] > 1 else ''}, d_model {cfg['d_model']}", model.parameter_count, te, secs))
        print(f"   {rows[-1][0]:<36} {rows[-1][1]:>8,} weights | test {te:.4f} ({bits_per_char(te):.2f} bpc) | {secs:5.1f}s")
    print("\n   Model                                 Weights   Test loss   Bits/char")
    print("   ------------------------------------  -------   ---------   ---------")
    for name, key in [("Random guessing (71 chars)", "random"), ("06a SimpleRNN (hidden 64)", "rnn"), ("06a CharLSTM (hidden 64)", "lstm")]:
        r = LESSON_06A_RESULTS[key]
        print(f"   {name:<36}  {r['params']:>7,}   {r['test_loss']:>9.4f}   {r['bpc']:>9.2f}")
    for name, params, te, _ in rows:
        print(f"   {name:<36}  {params:>7,}   {te:>9.4f}   {bits_per_char(te):>9.2f}")


# ---------------------------------------------------------------------- #
# main
# ---------------------------------------------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny character-level GPT on Alice in Wonderland.")
    parser.add_argument("--layers", type=int, default=DEFAULTS["n_layers"], help="Transformer blocks (default 2)")
    parser.add_argument("--heads", type=int, default=DEFAULTS["n_heads"], help="attention heads per block (default 4)")
    parser.add_argument("--d-model", type=int, default=DEFAULTS["d_model"], help="vector size per character (default 64)")
    parser.add_argument("--block-size", type=int, default=DEFAULTS["block_size"], help="characters of context (default 64)")
    parser.add_argument("--pos", choices=["learned", "sinusoidal"], default="learned", help="position encoding")
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"], help="AdamW learning rate (default 3e-3)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for PyTorch (fixed for repeatable numbers)")
    parser.add_argument("--trace", action="store_true", help="autograd worked step and gradient check, then exit")
    parser.add_argument("--compare", action="store_true", help="train several shapes and compare with 06a")
    parser.add_argument("--no-svg", action="store_true", help="don't write docs/images/alice_progression.svg")
    parser.add_argument("--no-save", action="store_true", help="don't save data/alice_gpt.pt")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    text, vocab, train_ids, test_ids = load_alice_splits()
    if args.trace:
        print_autograd_step(vocab)
        return
    print(f"Loaded Alice's Adventures in Wonderland: {len(text):,} chars, vocab V={vocab.size} chars, "
          f"train={len(train_ids):,}, test={len(test_ids):,} (same split as Lesson 06a)")
    print(f"PyTorch {torch.__version__} on CPU, {args.threads} threads\n")
    if args.compare:
        run_compare(vocab, train_ids, test_ids, args)
        return

    t0 = time.perf_counter()
    model, history = train_model(vocab, train_ids, test_ids, d_model=args.d_model, n_layers=args.layers,
                                 n_heads=args.heads, block_size=args.block_size, pos=args.pos,
                                 batch_size=args.batch_size, steps=args.steps, lr=args.lr, seed=args.seed)
    secs = time.perf_counter() - t0
    te = history[-1]["testLoss"]
    lstm = LESSON_06A_RESULTS["lstm"]
    print(f"\nParameters: {model.parameter_count:,} | Final unseen test loss: {te:.4f} "
          f"({bits_per_char(te):.2f} bits/char) | {secs:.0f}s")
    print(f"Lesson 06a's CharLSTM on the same windows: {lstm['test_loss']:.4f} ({lstm['bpc']:.2f} bits/char, "
          f"{lstm['params']:,} weights)\n")
    print(model.generate(vocab, "Alice ", length=280, temperature=0.75, seed=args.seed + 99))

    if not args.no_save:
        model.save(DEFAULT_CKPT, vocab, extra={"history": history})
        print(f"\nSaved {os.path.relpath(DEFAULT_CKPT, HERE)}")
    if not args.no_svg:
        write_progression_svg(
            history, PROGRESSION_SVG,
            f"From random noise to Wonderland prose: {args.layers}-layer, {args.heads}-head tiny GPT on alice.txt",
        )
        print(f"Wrote {os.path.relpath(PROGRESSION_SVG, HERE)}")


if __name__ == "__main__":
    main()
