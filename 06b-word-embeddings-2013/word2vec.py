"""
Word Embeddings from Scratch: Skip-Gram with Negative Sampling (2013)
=====================================================================

In Lesson 06a, every character entered the network as a **one-hot vector**: all
zeros except a single `1`. If we did the same for 50,000 English words, `"cat"`
and `"kitten"` would have dot product `0.0` -- just as unrelated to the network
as `"cat"` and `"teacup"`!

In 1957, linguist J. R. Firth wrote:
    "You shall know a word by the company it keeps."

In 2013, Tomas Mikolov and colleagues at Google turned Firth's sentence into a
remarkably cheap algorithm called **word2vec (Skip-Gram with Negative Sampling)**:

  1. Give every word `w` in a vocabulary of size `V` a short, dense vector of
     `D` numbers (say `D = 24` instead of `50,000` zeros):
       * `W_in[w]`  : when `w` is the **center** word
       * `W_out[w]` : when `w` is a **nearby context** word

  2. Slide a small window across real text. For each true `(center, context)`
     pair, also draw `K` random **negative (noise) words** that did *not* appear
     nearby, and train tiny binary sigmoids:
       * `sigmoid(W_in[center] . W_out[context])  -> 1`  (pull neighbours closer!)
       * `sigmoid(W_in[center] . W_out[noise_k])  -> 0`  (push non-neighbours apart!)

  3. Notice the gradient! For sigmoid + binary cross-entropy, the blame on each
     dot product is once again Lesson 03's **`probability - target`**:
       * positive pair : `(p_pos - 1.0)` (negative -> pulls vectors together)
       * negative noise: `(p_neg - 0.0)` (positive -> pushes vectors apart)

Words that appear in the same contexts (`"the ___ ruled the palace"`, `"Alice
said to the ___"`) get pulled toward the *same* context vectors, forcing their
own vectors to sit right next to each other in `D`-dimensional space!
"""

from __future__ import annotations

from collections import Counter
import os
import re
import numpy as np

WORD_RE = re.compile(r"[a-z]+")


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def tokenize(text: str) -> list[str]:
    """Lowercase alphabetic word tokens."""
    return WORD_RE.findall(text.lower())


# ---------------------------------------------------------------------- #
# Vocabulary, frequent-word subsampling, and 0.75-smoothed noise table
# ---------------------------------------------------------------------- #
class Vocabulary:
    """Word-to-ID lookup plus Mikolov's subsampling and negative-sampling CDF."""

    def __init__(self, words: list[str], counts: list[int]):
        self.words = list(words)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.size = len(self.words)
        self.word_to_ix = {w: i for i, w in enumerate(self.words)}
        self.ix_to_word = {i: w for i, w in enumerate(self.words)}

        total = float(np.sum(self.counts))
        self.freqs = self.counts / max(1.0, total)

        # Mikolov et al. (2013): raise word counts to the 0.75 power so rare
        # words get sampled as negative examples slightly more often than their
        # raw frequency, while "the" gets sampled slightly less often.
        smoothed = np.power(self.counts.astype(np.float64), 0.75)
        self.neg_probs = smoothed / np.sum(smoothed)
        self._neg_cdf = np.cumsum(self.neg_probs)
        self._neg_cdf[-1] = 1.0

    @classmethod
    def from_tokens(cls, tokens: list[str], min_count: int = 5, max_vocab: int = 4000) -> "Vocabulary":
        counter = Counter(tokens)
        kept = [(w, c) for w, c in counter.items() if c >= min_count]
        # Sort by descending frequency, then alphabetically for 100% determinism
        kept.sort(key=lambda wc: (-wc[1], wc[0]))
        kept = kept[:max_vocab]
        return cls([w for w, _ in kept], [c for _, c in kept])

    def encode_tokens(self, tokens: list[str]) -> np.ndarray:
        return np.array([self.word_to_ix[w] for w in tokens if w in self.word_to_ix], dtype=np.int64)

    def subsample(self, token_ids: np.ndarray, threshold: float, rng: np.random.Generator) -> np.ndarray:
        """Randomly drop ultra-frequent stop words like `'the'` and `'and'`.

        Keep probability from Mikolov et al. (2013):
            P(keep w) = min(1, sqrt(t / f(w)) + t / f(w))
        If `threshold <= 0`, every token is kept unchanged.
        """
        if threshold <= 0.0:
            return token_ids
        f = self.freqs[token_ids]
        ratio = threshold / np.maximum(f, 1e-12)
        keep_prob = np.minimum(1.0, np.sqrt(ratio) + ratio)
        mask = rng.random(len(token_ids)) < keep_prob
        return token_ids[mask]

    def sample_negatives(self, shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
        u = rng.random(shape)
        return np.searchsorted(self._neg_cdf, u, side="right").astype(np.int64)


def build_skipgram_pairs(
    token_ids: np.ndarray,
    window: int,
    rng: np.random.Generator,
    dynamic_window: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(center_id, context_id)` pairs across the token stream.

    Vectorised across offsets `-window .. +window` so 30,000 tokens take ~2 ms!
    """
    n = len(token_ids)
    if dynamic_window:
        radii = rng.integers(1, window + 1, size=n)
    else:
        radii = np.full(n, window, dtype=np.int64)

    centers_list = []
    contexts_list = []
    idx = np.arange(n)
    for offset in range(-window, window + 1):
        if offset == 0:
            continue
        valid = (np.abs(offset) <= radii) & (idx + offset >= 0) & (idx + offset < n)
        c_pos = idx[valid]
        centers_list.append(token_ids[c_pos])
        contexts_list.append(token_ids[c_pos + offset])

    centers = np.concatenate(centers_list)
    contexts = np.concatenate(contexts_list)
    perm = rng.permutation(len(centers))
    return centers[perm], contexts[perm]


# ---------------------------------------------------------------------- #
# Skip-Gram with Negative Sampling (SGNS)
# ---------------------------------------------------------------------- #
class SkipGramWord2Vec:
    """Pure-NumPy Skip-Gram Word2Vec model trained with Negative Sampling."""

    def __init__(self, vocab_size: int, dim: int = 24, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        # Small 1/sqrt(D) starting vectors so initial dot products sit near 0
        # (`sigmoid(0) = 0.5`), right in the steep middle of the sigmoid curve.
        scale = 0.5 / np.sqrt(self.dim)
        self.W_in = rng.normal(0.0, scale, size=(self.vocab_size, self.dim))
        self.W_out = rng.normal(0.0, scale, size=(self.vocab_size, self.dim))

    @property
    def parameter_count(self) -> int:
        return int(self.W_in.size + self.W_out.size)

    def embeddings(self, combine_context: bool = False) -> np.ndarray:
        """Return the `(V, D)` word vectors.

        By default these are the center-word vectors `W_in` (the classic word2vec
        output). `combine_context=True` averages in the context vectors `W_out`.
        """
        if combine_context:
            return 0.5 * (self.W_in + self.W_out)
        return self.W_in.copy()

    def unit_embeddings(self, combine_context: bool = False) -> np.ndarray:
        mat = self.embeddings(combine_context=combine_context)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-12)

    def pair_loss_and_grads(
        self,
        center_id: int,
        context_id: int,
        neg_ids: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Exact single-example SGNS forward & backward pass (for `--trace` & checks)."""
        v_c = self.W_in[center_id]            # (D,)   -- row lookup == one_hot @ W_in!
        u_pos = self.W_out[context_id]        # (D,)
        u_neg = self.W_out[neg_ids]           # (K, D)

        score_pos = float(np.dot(v_c, u_pos))
        scores_neg = u_neg @ v_c              # (K,)

        p_pos = float(sigmoid(score_pos))     # want -> 1.0
        p_neg = sigmoid(scores_neg)           # want -> 0.0

        loss = float(
            -np.log(max(1e-12, p_pos))
            - np.sum(np.log(np.clip(1.0 - p_neg, 1e-12, 1.0)))
        )

        # Lesson 03's exact `prob - target` rule!
        blame_pos = p_pos - 1.0               # negative -> pulls v_c toward u_pos
        blame_neg = p_neg                     # positive -> pushes v_c away from u_neg

        grad_v_c = blame_pos * u_pos + blame_neg @ u_neg     # (D,)
        grad_u_pos = blame_pos * v_c                         # (D,)
        grad_u_neg = blame_neg[:, None] * v_c[None, :]       # (K, D)

        info = {
            "scorePos": score_pos,
            "scoresNeg": scores_neg,
            "probPos": p_pos,
            "probsNeg": p_neg,
            "blamePos": blame_pos,
            "blamesNeg": blame_neg,
        }
        return loss, grad_v_c, grad_u_pos, grad_u_neg, info

    def train_batch(
        self,
        centers: np.ndarray,
        contexts: np.ndarray,
        negatives: np.ndarray,
        lr: float,
    ) -> float:
        """Vectorised mini-batch SGNS update over `B` `(center, context, K negs)` tuples."""
        v_c = self.W_in[centers]                              # (B, D)
        u_pos = self.W_out[contexts]                          # (B, D)
        u_neg = self.W_out[negatives]                         # (B, K, D)

        score_pos = np.sum(v_c * u_pos, axis=-1)              # (B,)
        scores_neg = np.einsum("bd,bkd->bk", v_c, u_neg)      # (B, K)

        p_pos = sigmoid(score_pos)                            # (B,)
        p_neg = sigmoid(scores_neg)                           # (B, K)

        loss = float(
            np.mean(
                -np.log(np.clip(p_pos, 1e-12, 1.0))
                - np.sum(np.log(np.clip(1.0 - p_neg, 1e-12, 1.0)), axis=-1)
            )
        )

        g_pos = (p_pos - 1.0)[:, None]                        # (B, 1)
        g_neg = p_neg[:, :, None]                             # (B, K, 1)

        grad_vc = g_pos * u_pos + np.sum(g_neg * u_neg, axis=1)   # (B, D)
        grad_upos = g_pos * v_c                                   # (B, D)
        grad_uneg = g_neg * v_c[:, None, :]                       # (B, K, D)

        # Accumulate updates safely when a word appears more than once in the batch
        np.add.at(self.W_in, centers, -lr * grad_vc)
        np.add.at(self.W_out, contexts, -lr * grad_upos)
        np.add.at(self.W_out, negatives.reshape(-1), -lr * grad_uneg.reshape(-1, self.dim))
        return loss

    # ------------------------------------------------------------------ #
    # Similarity, nearest neighbours, vector analogies, and 2D PCA
    # ------------------------------------------------------------------ #
    def cosine_similarity(self, vocab: Vocabulary, w1: str, w2: str) -> float:
        u = self.unit_embeddings()
        i1, i2 = vocab.word_to_ix[w1], vocab.word_to_ix[w2]
        return float(np.dot(u[i1], u[i2]))

    def nearest_neighbors(self, vocab: Vocabulary, word: str, top_k: int = 6) -> list[tuple[str, float]]:
        if word not in vocab.word_to_ix:
            raise KeyError(f"Word {word!r} is not in vocabulary ({vocab.size} words).")
        u = self.unit_embeddings()
        idx = vocab.word_to_ix[word]
        sims = u @ u[idx]
        order = np.argsort(-sims)
        out: list[tuple[str, float]] = []
        for j in order:
            if int(j) == idx:
                continue
            out.append((vocab.ix_to_word[int(j)], float(sims[j])))
            if len(out) >= top_k:
                break
        return out

    def analogy(
        self,
        vocab: Vocabulary,
        a: str,
        b: str,
        c: str,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Solve `a is to b as c is to ?` via `unit(b) - unit(a) + unit(c)`."""
        for w in (a, b, c):
            if w not in vocab.word_to_ix:
                raise KeyError(f"Word {w!r} is not in vocabulary.")
        u = self.unit_embeddings()
        ia, ib, ic = vocab.word_to_ix[a], vocab.word_to_ix[b], vocab.word_to_ix[c]
        query = u[ib] - u[ia] + u[ic]
        query = query / max(1e-12, float(np.linalg.norm(query)))
        sims = u @ query
        excluded = {ia, ib, ic}
        order = np.argsort(-sims)
        out: list[tuple[str, float]] = []
        for j in order:
            if int(j) in excluded:
                continue
            out.append((vocab.ix_to_word[int(j)], float(sims[j])))
            if len(out) >= top_k:
                break
        return out

    def save(self, path: str, vocab: Vocabulary) -> None:
        np.savez_compressed(
            path,
            words=np.array(vocab.words),
            counts=vocab.counts,
            W_in=self.W_in,
            W_out=self.W_out,
        )

    @classmethod
    def load(cls, path: str) -> tuple["SkipGramWord2Vec", Vocabulary]:
        with np.load(path, allow_pickle=False) as data:
            words = [str(w) for w in data["words"].tolist()]
            counts = data["counts"].astype(np.int64).tolist()
            vocab = Vocabulary(words, counts)
            W_in = data["W_in"].astype(np.float64)
            model = cls(vocab.size, dim=W_in.shape[1], seed=0)
            model.W_in = W_in
            model.W_out = data["W_out"].astype(np.float64)
            return model, vocab


def pca_2d(vectors: np.ndarray, anchor_index: int = 0) -> np.ndarray:
    """Project `(N, D)` vectors onto their top 2 principal axes via SVD (5 lines!).

    Fixes the sign of each axis using `anchor_index` so plots never flip
    upside-down across training epochs.
    """
    centered = vectors - np.mean(vectors, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T  # (D, 2)
    coords = centered @ basis
    if len(coords) > anchor_index:
        for col in range(2):
            if coords[anchor_index, col] < 0:
                coords[:, col] *= -1.0
    max_abs = float(np.max(np.abs(coords)))
    if max_abs > 1e-12:
        coords = coords / max_abs
    return coords


def ascii_scatter_2d(words: list[str], coords_2d: np.ndarray, width: int = 66, height: int = 20) -> str:
    """Render 2D word coordinates onto a plain-text terminal canvas."""
    grid = [[" " for _ in range(width)] for _ in range(height)]
    for r in range(height):
        grid[r][width // 2] = "|"
    for c in range(width):
        grid[height // 2][c] = "-"
    grid[height // 2][width // 2] = "+"

    xs = coords_2d[:, 0]
    ys = coords_2d[:, 1]
    x_lo, x_hi = float(np.min(xs)) - 0.08, float(np.max(xs)) + 0.08
    y_lo, y_hi = float(np.min(ys)) - 0.08, float(np.max(ys)) + 0.08

    for word, (x, y) in zip(words, coords_2d):
        col = int(round((x - x_lo) / max(1e-9, x_hi - x_lo) * (width - len(word) - 2)))
        row = int(round((1.0 - (y - y_lo) / max(1e-9, y_hi - y_lo)) * (height - 1)))
        row = max(0, min(height - 1, row))
        col = max(0, min(width - len(word) - 1, col))
        label = f"*{word}"
        # Avoid overwriting an already-placed word if possible
        if any(ch.isalpha() for ch in grid[row][col : col + len(label)]):
            if row + 1 < height and not any(ch.isalpha() for ch in grid[row + 1][col : col + len(label)]):
                row += 1
            elif row - 1 >= 0 and not any(ch.isalpha() for ch in grid[row - 1][col : col + len(label)]):
                row -= 1
        for k, ch in enumerate(label):
            if col + k < width:
                grid[row][col + k] = ch

    border = "+" + "-" * width + "+"
    body = "\n".join("|" + "".join(r) + "|" for r in grid)
    return f"{border}\n{body}\n{border}"


def resolve_alice_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    shared = os.path.normpath(os.path.join(here, "..", "06a-recurrent-networks-1997", "data", "alice.txt"))
    if os.path.isfile(shared):
        return shared
    raise FileNotFoundError(
        f"Expected shared Alice text at {shared}. Run `python3 ../06a-recurrent-networks-1997/download_alice.py` first."
    )
