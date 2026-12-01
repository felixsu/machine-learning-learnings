"""
Word Vectors Without a Neural Network: Count Table + SVD (the 1990 route)
=========================================================================

Before word2vec, people built word vectors by **counting**. Latent Semantic
Analysis (Deerwester, Dumais, Landauer et al., 1990) filled a big table with how
often words appear together, then squeezed it down with Singular Value
Decomposition (SVD), the same tool `pca_2d` in `word2vec.py` uses.

This script does exactly that on the same text, vocabulary and window as
`train_embeddings.py`:

  1. **Count.** `C[w, c]` = how often word `c` appears within `window` words of
     word `w` (a `V x V` table, `596 x 596` for *Alice*).
  2. **Reweight (PPMI).** Raw counts are dominated by "the" and "said", so keep
     only "more often than chance":
         PMI(w, c) = log( P(w, c) / (P(w) * P(c)) )
     and set negative values to 0 (Positive PMI). `P(c)` uses counts raised to
     0.75, the same smoothing word2vec uses for its noise words.
  3. **Compress.** SVD keeps the `D = 24` strongest directions of the table:
     every word becomes 24 numbers.

No training, no learning rate, no random start: the result is fixed by the
text. Levy & Goldberg (2014) proved that Skip-Gram with Negative Sampling is
implicitly factorising (almost) this same PMI table, which is why the nearest
neighbours below look so much like word2vec's.

Usage:
    python3 count_vectors.py                       # Alice: counts, SVD vectors, vs word2vec
    python3 count_vectors.py --word dormouse       # neighbours of one word, both methods
    python3 count_vectors.py --corpus royal        # the controlled kingdom corpus
"""

from __future__ import annotations

import argparse

import numpy as np

from explore_words import load_or_train
from train_embeddings import ROYAL_ANALOGY_TESTS, load_corpus_tokens
from word2vec import Vocabulary

DEFAULT_WORDS = {
    "alice": ["rabbit", "queen", "three"],
    "royal": ["king", "queen", "paris"],
}
DEFAULT_PAIRS = {
    "alice": [("hatter", "hare"), ("rabbit", "white")],
    "royal": [("king", "queen"), ("paris", "rome")],
}


def count_table(token_ids: np.ndarray, vocab_size: int, window: int = 3) -> np.ndarray:
    """`C[w, c]`: how often `c` appears within `window` words of `w`."""
    counts = np.zeros((vocab_size, vocab_size))
    n = len(token_ids)
    for offset in range(-window, window + 1):
        if offset == 0:
            continue
        lo, hi = max(0, -offset), min(n, n - offset)
        # every (center, context) pair at this distance, all at once
        np.add.at(counts, (token_ids[lo:hi], token_ids[lo + offset:hi + offset]), 1.0)
    return counts


def ppmi(counts: np.ndarray, power: float = 0.75) -> np.ndarray:
    """Positive pointwise mutual information: log(observed / expected), floored at 0."""
    total = counts.sum()
    p_w = counts.sum(axis=1, keepdims=True) / total
    smoothed = counts.sum(axis=0, keepdims=True) ** power
    p_c = smoothed / smoothed.sum()
    with np.errstate(divide="ignore"):
        pmi = np.log((counts / total) / (p_w * p_c))
    return np.where(np.isfinite(pmi), np.maximum(pmi, 0.0), 0.0)


def svd_vectors(table: np.ndarray, dim: int = 24) -> np.ndarray:
    """Keep the `dim` strongest SVD directions: one row of `dim` numbers per word."""
    u, s, _ = np.linalg.svd(table, full_matrices=False)
    return u[:, :dim] * np.sqrt(s[:dim])


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def neighbours(vectors: np.ndarray, vocab: Vocabulary, word: str, top_k: int = 5) -> list[tuple[str, float]]:
    u = unit(vectors)
    i = vocab.word_to_ix[word]
    sims = u @ u[i]
    sims[i] = -np.inf
    return [(vocab.ix_to_word[int(j)], float(sims[j])) for j in np.argsort(-sims)[:top_k]]


def cosine(vectors: np.ndarray, vocab: Vocabulary, a: str, b: str) -> float:
    u = unit(vectors)
    return float(u[vocab.word_to_ix[a]] @ u[vocab.word_to_ix[b]])


def analogy(vectors: np.ndarray, vocab: Vocabulary, a: str, b: str, c: str) -> tuple[str, float]:
    """`a is to b as c is to ?` with unit vectors, exactly like `SkipGramWord2Vec.analogy`."""
    u = unit(vectors)
    query = u[vocab.word_to_ix[b]] - u[vocab.word_to_ix[a]] + u[vocab.word_to_ix[c]]
    sims = u @ (query / np.linalg.norm(query))
    for w in (a, b, c):
        sims[vocab.word_to_ix[w]] = -np.inf
    j = int(np.argmax(sims))
    return vocab.ix_to_word[j], float(sims[j])


def fmt(nns: list[tuple[str, float]]) -> str:
    return ", ".join(f"{w} ({s:+.2f})" for w, s in nns)


def main():
    parser = argparse.ArgumentParser(description="Build word vectors by counting + SVD, and compare with word2vec.")
    parser.add_argument("--corpus", choices=["alice", "royal"], default="alice")
    parser.add_argument("--dim", type=int, default=24, help="SVD directions kept per word (default: 24)")
    parser.add_argument("--window", type=int, default=3, help="Count words within +-window (default: 3)")
    parser.add_argument("--word", default=None, help="Show neighbours of this word instead of the defaults")
    args = parser.parse_args()

    tokens, vocab = load_corpus_tokens(args.corpus)
    ids = vocab.encode_tokens(tokens)
    counts = count_table(ids, vocab.size, window=args.window)
    ix = vocab.word_to_ix

    print(f"=== Step 1: count table for {args.corpus.upper()} (window +-{args.window}) ===")
    print(f"  {vocab.size} x {vocab.size} = {vocab.size * vocab.size:,} cells, "
          f"{int((counts > 0).sum()):,} non-zero, {int(counts.sum()):,} word pairs counted")
    words = [args.word] if args.word else DEFAULT_WORDS[args.corpus]
    for w in words:
        if w not in ix:
            raise SystemExit(f"{w!r} is not in the {args.corpus} vocabulary ({vocab.size} words).")
    probe = words[0]
    row = counts[ix[probe]]
    top = np.argsort(-row)[:8]
    print(f"  most frequent neighbours of {probe!r}: "
          + ", ".join(f"{vocab.ix_to_word[int(j)]} {int(row[j])}" for j in top))

    table = ppmi(counts)
    row = table[ix[probe]]
    top = np.argsort(-row)[:8]
    print(f"\n=== Step 2: PPMI (more often than chance) ===")
    print(f"  strongest PPMI neighbours of {probe!r}: "
          + ", ".join(f"{vocab.ix_to_word[int(j)]} {row[j]:.2f}" for j in top))

    vectors = svd_vectors(table, dim=args.dim)
    print(f"\n=== Step 3: SVD keeps {args.dim} numbers per word ({vocab.size} x {vocab.size} -> {vocab.size} x {args.dim}) ===")
    print(f"  {probe!r} = [" + ", ".join(f"{x:+.2f}" for x in vectors[ix[probe], :6]) + ", ...]")

    model, w2v_vocab = load_or_train(args.corpus)
    w2v = model.embeddings()
    assert w2v_vocab.words == vocab.words, "word2vec checkpoint uses a different vocabulary"

    print(f"\n=== Nearest neighbours: counting + SVD vs word2vec (both D={args.dim if args.dim == model.dim else f'{args.dim} vs {model.dim}'}) ===")
    for w in words:
        print(f"  {w:<9} count+SVD -> {fmt(neighbours(vectors, vocab, w))}")
        print(f"  {'':<9} word2vec  -> {fmt(neighbours(w2v, vocab, w))}")
    if not args.word:
        print()
        for a, b in DEFAULT_PAIRS[args.corpus]:
            print(f"  cos({a}, {b}): count+SVD {cosine(vectors, vocab, a, b):+.4f} | word2vec {cosine(w2v, vocab, a, b):+.4f}")
    if args.corpus == "royal" and not args.word:
        print("\n=== Analogies (b - a + c), rank #1 answer ===")
        hits = {"count": 0, "w2v": 0}
        for a, b, c, want in ROYAL_ANALOGY_TESTS:
            got_c, s_c = analogy(vectors, vocab, a, b, c)
            got_w, s_w = analogy(w2v, vocab, a, b, c)
            hits["count"] += got_c == want
            hits["w2v"] += got_w == want
            print(f"  {b} - {a} + {c:<8} -> count+SVD {got_c} ({s_c:+.2f}) | word2vec {got_w} ({s_w:+.2f})   want {want}")
        print(f"  right: count+SVD {hits['count']} / {len(ROYAL_ANALOGY_TESTS)} | word2vec {hits['w2v']} / {len(ROYAL_ANALOGY_TESTS)}")


if __name__ == "__main__":
    main()
