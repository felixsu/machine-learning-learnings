"""
Self-Attention From Scratch in NumPy (2017)
===========================================

Lesson 06a's recurrent networks read text one character at a time, squeezing
everything they have seen into one hidden vector. To use a word 30 steps back,
the signal has to survive 30 multiplications, and training must run the steps
one after another.

In 2017, Ashish Vaswani and colleagues at Google ("Attention Is All You Need")
dropped the recurrence entirely. Every position looks at every earlier position
**directly**, in one step, and decides how much of each one to take:

    query  q = x @ W_q    "what am I looking for?"
    key    k = x @ W_k    "what do I contain?"
    value  v = x @ W_v    "what do I hand over if you pick me?"

    scores  = Q @ K.T / sqrt(d_k)        how well each query matches each key
    weights = softmax(scores + mask)     each row sums to 1 (Lesson 03's softmax!)
    output  = weights @ V                a weighted blend of the values

This file has no PyTorch at all: it is the whole attention computation in a
few lines of NumPy, so nothing in `gpt.py` is magic. `gpt.py` checks that its
PyTorch attention head gives the same numbers as `single_head()` below.

Run it to see every number of the worked example in HOW_IT_WORKS.md section 3:

    python3 attention_numpy.py              # "the white rabbit", step by step
    python3 attention_numpy.py --no-mask    # the same, if words could see the future
    python3 attention_numpy.py --positions  # the sinusoidal positional encoding table
"""

from __future__ import annotations

import argparse

import numpy as np

# A shade ramp for ASCII heatmaps: ' ' = 0.0 (ignored) ... '@' = 1.0 (all attention).
SHADES = " .:-=+*#%@"


# ---------------------------------------------------------------------- #
# The building blocks
# ---------------------------------------------------------------------- #


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Lesson 03's softmax along `axis`: subtract the max, exponentiate, divide by the sum."""
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(T: int) -> np.ndarray:
    """(T, T) mask: 0 where position i may look at position j (j <= i), -inf for the future.

    Adding -inf before softmax makes e^-inf = 0, so a word gets exactly zero
    attention on anything that comes after it. A language model has to predict
    the next character, so it must never peek at it.
    """
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    return np.where(future, -np.inf, 0.0)


def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = True
) -> dict[str, np.ndarray]:
    """Attention for one head. Q, K: (T, d_k); V: (T, d_v).

    Returns every intermediate so the worked example can print them:
    raw scores, scaled scores, masked scores, attention weights and the output.
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T                      # (T, T): query i . key j
    scaled = scores / np.sqrt(d_k)        # keep the softmax out of its flat tails
    masked = scaled + causal_mask(len(Q)) if causal else scaled
    weights = softmax(masked, axis=-1)    # each row sums to 1
    out = weights @ V                     # (T, d_v): blend of values
    return {"scores": scores, "scaled": scaled, "masked": masked, "weights": weights, "out": out}


def single_head(
    x: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray, causal: bool = True
) -> dict[str, np.ndarray]:
    """One attention head: project x (T, D) into queries, keys and values, then attend."""
    Q, K, V = x @ W_q, x @ W_k, x @ W_v
    result = scaled_dot_product_attention(Q, K, V, causal=causal)
    result.update({"Q": Q, "K": K, "V": V})
    return result


def sinusoidal_positions(T: int, d: int) -> np.ndarray:
    """The 2017 paper's positional encoding, shape (T, d).

    Even columns: sin(pos / 10000^(i/d)); odd columns: cos(...) at the same
    frequency. Each position gets a unique pattern of slow and fast waves, which
    is added to the token embedding so the model knows *where* each token sits.
    """
    pos = np.arange(T)[:, None].astype(np.float64)
    i = np.arange(0, d, 2)[None, :].astype(np.float64)
    angle = pos / np.power(10000.0, i / d)
    pe = np.zeros((T, d), dtype=np.float64)
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle[:, : d // 2])
    return pe


def ascii_heatmap(weights: np.ndarray, row_labels: list[str], col_labels: list[str]) -> str:
    """Draw an attention matrix with one shade character per cell (rows look at columns)."""
    w_row = max(len(r) for r in row_labels)
    lines = [" " * (w_row + 3) + " ".join(c[0] for c in col_labels)]  # first letter of each column
    for label, row in zip(row_labels, weights):
        cells = " ".join(SHADES[min(len(SHADES) - 1, int(round(v * (len(SHADES) - 1))))] for v in row)
        lines.append(f"{label:>{w_row}} | {cells}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- #
# The worked example: "the white rabbit"
# ---------------------------------------------------------------------- #

WORDS = ["the", "white", "rabbit"]

# 4 hand-picked embedding features: [article, adjective, noun, always-on].
EMBEDDINGS = np.array(
    [
        [1.0, 0.0, 0.0, 1.0],  # the
        [0.0, 1.0, 0.0, 1.0],  # white
        [0.0, 0.0, 1.0, 1.0],  # rabbit
    ]
)

# Queries (d_k = 2): a noun asks "which adjective describes me?" (column 0);
# every word also asks a little for "the start of the phrase" (column 1).
W_Q = np.array([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
# Keys: adjectives answer "I describe something" (column 0); articles mark the start (column 1).
W_K = np.array([[0.0, 1.0], [2.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
# Values: what each word hands over: [colour, animal].
W_V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])


def build_worked_step(causal: bool = True) -> dict:
    """Every number of one attention head on "the white rabbit" (camelCase, for the web app)."""
    r = single_head(EMBEDDINGS, W_Q, W_K, W_V, causal=causal)

    def clean(a: np.ndarray) -> list:
        # JSON has no -inf: masked cells become None.
        return [[None if not np.isfinite(v) else round(float(v), 6) for v in row] for row in a]

    return {
        "words": WORDS,
        "features": ["article", "adjective", "noun", "always-on"],
        "embeddings": EMBEDDINGS.tolist(),
        "dK": int(W_Q.shape[1]),
        "Wq": W_Q.tolist(),
        "Wk": W_K.tolist(),
        "Wv": W_V.tolist(),
        "Q": clean(r["Q"]),
        "K": clean(r["K"]),
        "V": clean(r["V"]),
        "scores": clean(r["scores"]),
        "scaled": clean(r["scaled"]),
        "masked": clean(r["masked"]),
        "weights": clean(r["weights"]),
        "out": clean(r["out"]),
        "causal": causal,
    }


def _fmt_row(row, width: int = 7) -> str:
    return "[" + " ".join(("-inf" if v is None else f"{v:+.4f}").rjust(width) for v in row) + "]"


def print_worked_step(causal: bool = True) -> None:
    w = build_worked_step(causal=causal)
    words = w["words"]
    print(f'Worked self-attention example: "{" ".join(words)}" (1 head, d_k = {w["dK"]}, '
          f'{"causal mask ON" if causal else "NO mask: words can see the future"})\n')

    print("1) Embeddings x (features: " + ", ".join(w["features"]) + ")")
    for word, row in zip(words, w["embeddings"]):
        print(f"   {word:>6} = {row}")

    print("\n2) Project each word into a query, key and value (q = x W_q, k = x W_k, v = x W_v)")
    print(f"   {'':>6}   {'query q':>17}   {'key k':>17}   {'value v':>17}")
    for i, word in enumerate(words):
        print(f"   {word:>6}   {_fmt_row(w['Q'][i])}   {_fmt_row(w['K'][i])}   {_fmt_row(w['V'][i])}")

    print(f"\n3) Scores: every query . every key (rows look at columns), divided by sqrt(d_k) = {np.sqrt(w['dK']):.4f}")
    print(f"   {'':>6}   " + "".join(f"{c:>9}" for c in words))
    for i, word in enumerate(words):
        print(f"   {word:>6}   " + "".join(("-inf" if v is None else f"{v:+.4f}").rjust(9) for v in w["masked"][i]))

    print("\n4) Softmax along each row -> attention weights (each row sums to 1)")
    print(f"   {'':>6}   " + "".join(f"{c:>9}" for c in words))
    for i, word in enumerate(words):
        print(f"   {word:>6}   " + "".join(f"{v:9.4f}" for v in w["weights"][i]))
    print()
    print("   " + ascii_heatmap(np.array(w["weights"]), words, words).replace("\n", "\n   "))

    print("\n5) Output = weights @ V: each word becomes a blend of the values it attended to")
    for i, word in enumerate(words):
        print(f"   {word:>6} -> [colour, animal] = {_fmt_row(w['out'][i])}")

    rabbit = w["weights"][2]
    print(f'\n"rabbit" spends {rabbit[1]:.1%} of its attention on "white", {rabbit[0]:.1%} on "the" '
          f'and {rabbit[2]:.1%} on itself,\nso its output now carries colour = {w["out"][2][0]:.4f}: '
          'the noun has picked up its adjective in one step.')


def print_positions(T: int = 6, d: int = 4) -> None:
    pe = sinusoidal_positions(T, d)
    print(f"Sinusoidal positional encoding, {T} positions x {d} dimensions (added to each token embedding):\n")
    cols = [f"{'sin' if j % 2 == 0 else 'cos'}(p/10000^{(j - j % 2) / d:.1f})" for j in range(d)]
    print("   pos " + "".join(f"{c:>20}" for c in cols))
    for p in range(T):
        print(f"   {p:>3} " + "".join(f"{v:+20.4f}" for v in pe[p]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-attention, worked by hand in NumPy.")
    parser.add_argument("--no-mask", action="store_true", help="drop the causal mask (words may look at later words)")
    parser.add_argument("--positions", action="store_true", help="print the sinusoidal positional encoding table")
    args = parser.parse_args()
    if args.positions:
        print_positions()
        return
    print_worked_step(causal=not args.no_mask)


if __name__ == "__main__":
    main()
