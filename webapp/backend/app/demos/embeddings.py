"""Training trace builder for Lesson 06b (Word embeddings: Skip-Gram Word2Vec).

Imports and runs `06b-word-embeddings-2013/word2vec.py` and
`train_embeddings.py` directly via `lesson_loader.load` so all nearest
neighbours, analogies, and worked-step numbers match the CLI scripts and docs.

Every epoch snapshot projects unit-normalised word vectors onto the final
epoch's 2D SVD principal axes so scrubbing the timeline smoothly animates words
organising from a random cloud into semantic neighbourhoods without axis flips.
"""

from __future__ import annotations

import base64
from collections import Counter
from functools import lru_cache
import sys
from typing import Literal, Optional
import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..lesson_loader import lesson_path, load

FOLDER = "06b-word-embeddings-2013"
ALICE_FOLDER = "06a-recurrent-networks-1997"
MAX_EPOCH_NEG_PRODUCT = 360  # e.g. 30 epochs * 12 negatives


class Params(BaseModel):
    corpus: Literal["alice", "royal"] = "alice"
    dim: int = Field(default=24, ge=4, le=64)
    window: int = Field(default=3, ge=1, le=6)
    negatives: int = Field(default=5, ge=1, le=12)
    epochs: Optional[int] = Field(default=None, ge=2, le=40)
    lr: float = Field(default=0.05, gt=0, le=0.5)
    seed: int = Field(default=1, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def fill_defaults(self):
        if self.epochs is None:
            self.epochs = 16 if self.corpus == "alice" else 30
        return self


def validate_params(p: Params) -> None:
    epochs = p.epochs or 16
    if epochs * p.negatives > MAX_EPOCH_NEG_PRODUCT:
        raise ValueError(
            f"epochs × negatives = {epochs * p.negatives} exceeds limit ({MAX_EPOCH_NEG_PRODUCT}); "
            "lower epochs or negatives."
        )


def FINGERPRINT_FILES():
    return [
        lesson_path(FOLDER, "word2vec.py"),
        lesson_path(FOLDER, "train_embeddings.py"),
        lesson_path(FOLDER, "data", "royal_kingdom.txt"),
        lesson_path(ALICE_FOLDER, "data", "alice.txt"),
    ]


def _load_lesson_modules():
    folder_dir = str(lesson_path(FOLDER))
    added = False
    if folder_dir not in sys.path:
        sys.path.insert(0, folder_dir)
        added = True
    try:
        w2v = load(FOLDER, "word2vec.py")
        tr = load(FOLDER, "train_embeddings.py")
        return w2v, tr
    finally:
        if added and folder_dir in sys.path:
            sys.path.remove(folder_dir)


def _pack_weights(arr: np.ndarray) -> dict:
    arr64 = np.asarray(arr, dtype=np.float64)
    max_abs = float(np.max(np.abs(arr64)))
    scale = max_abs / 32767.0 if max_abs > 0 else 1e-9
    quant = np.clip(np.round(arr64 / scale), -32767, 32767).astype("<i2")
    return {
        "shape": list(arr64.shape),
        "scale": round(scale, 10),
        "b64": base64.b64encode(quant.tobytes()).decode("ascii"),
    }


@lru_cache(maxsize=2)
def _cached_corpus(corpus: str):
    _, tr = _load_lesson_modules()
    tokens, vocab = tr.load_corpus_tokens(corpus)
    raw_counts = Counter(tokens)
    return tokens, vocab, raw_counts


PRESET_ANALOGIES = {
    "royal": [
        {"a": "man", "b": "king", "c": "woman", "label": "man : king :: woman : ?", "expected": "queen"},
        {"a": "boy", "b": "prince", "c": "girl", "label": "boy : prince :: girl : ?", "expected": "princess"},
        {"a": "france", "b": "paris", "c": "italy", "label": "france : paris :: italy : ?", "expected": "rome"},
        {"a": "france", "b": "paris", "c": "england", "label": "france : paris :: england : ?", "expected": "london"},
    ],
    "alice": [
        {"a": "king", "b": "queen", "c": "he", "label": "king : queen :: he : ?", "expected": "she (noisy at 27k words)"},
        {"a": "two", "b": "three", "c": "four", "label": "two : three :: four : ?", "expected": "five / times"},
        {"a": "hatter", "b": "hare", "c": "king", "label": "hatter : hare :: king : ?", "expected": "queen"},
    ],
}


def trace(p: Params, progress_cb=None) -> dict:
    validate_params(p)
    w2v, tr = _load_lesson_modules()
    tokens, vocab, raw_counts = _cached_corpus(p.corpus)
    raw_ids = vocab.encode_tokens(tokens)

    epochs = int(p.epochs or 16)
    _, _, dynamic, subsample_t = tr.DEFAULTS[p.corpus]

    model = w2v.SkipGramWord2Vec(vocab.size, dim=p.dim, seed=p.seed)
    rng = np.random.default_rng(p.seed)

    raw_unit_snapshots: list[tuple[int, float, int, np.ndarray]] = [
        (0, round(float((1 + p.negatives) * np.log(2.0)), 4), 0, model.unit_embeddings())
    ]

    if progress_cb:
        progress_cb(
            phase="training",
            epoch=0,
            totalEpochs=epochs,
            progress=0.05,
            message=f"Training Skip-Gram ({vocab.size} words × {p.dim}D)…",
        )

    batch_size = 128
    for ep in range(1, epochs + 1):
        kept_ids = vocab.subsample(raw_ids, threshold=subsample_t, rng=rng)
        centers, contexts = w2v.build_skipgram_pairs(
            kept_ids, window=p.window, rng=rng, dynamic_window=dynamic
        )
        n_pairs = len(centers)
        cur_lr = p.lr * (1.0 - 0.75 * (ep - 1) / epochs)
        ep_loss = 0.0
        for start in range(0, n_pairs, batch_size):
            end = min(n_pairs, start + batch_size)
            neg_mat = vocab.sample_negatives((end - start, p.negatives), rng=rng)
            ep_loss += model.train_batch(centers[start:end], contexts[start:end], neg_mat, lr=cur_lr) * (end - start)

        avg_loss = ep_loss / max(1, n_pairs)
        raw_unit_snapshots.append((ep, round(float(avg_loss), 4), int(n_pairs), model.unit_embeddings()))

        if progress_cb:
            progress_cb(
                phase="training",
                epoch=ep,
                totalEpochs=epochs,
                progress=round(0.05 + 0.88 * (ep / epochs), 3),
                message=f"Epoch {ep}/{epochs} · {n_pairs:,} pairs · SGNS loss {avg_loss:.3f}",
            )

    # Build a fixed 2D PCA camera from the final trained highlighted words so
    # scrubbing from Epoch 0 -> Final animates smoothly without axis flips!
    group_defs = tr.ALICE_GROUPS if p.corpus == "alice" else tr.ROYAL_GROUPS
    groups_out = []
    highlighted_indices: list[int] = []
    seen_hi: set[int] = set()

    for g_name, (color, w_list) in group_defs.items():
        idxs = [vocab.word_to_ix[w] for w in w_list if w in vocab.word_to_ix]
        groups_out.append({"name": g_name, "color": color, "wordIndices": idxs})
        for ix in idxs:
            if ix not in seen_hi:
                seen_hi.add(ix)
                highlighted_indices.append(ix)

    final_u = raw_unit_snapshots[-1][3]
    hi_vecs = final_u[highlighted_indices]
    mean_vec = np.mean(hi_vecs, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(hi_vecs - mean_vec, full_matrices=False)
    basis = vt[:2].T  # (D, 2)
    final_proj_hi = (hi_vecs - mean_vec) @ basis
    for col in range(2):
        if len(final_proj_hi) > 0 and final_proj_hi[0, col] < 0:
            basis[:, col] *= -1.0
    max_extent = max(1e-9, float(np.max(np.abs((final_u[highlighted_indices] - mean_vec) @ basis))))

    snapshots = []
    for ep_num, loss_val, n_pairs, u_mat in raw_unit_snapshots:
        proj = ((u_mat - mean_vec) @ basis) / max_extent
        coords_hi = [[round(float(proj[i, 0]), 4), round(float(proj[i, 1]), 4)] for i in highlighted_indices]
        snapshots.append({
            "epoch": ep_num,
            "loss": loss_val,
            "pairs": n_pairs,
            "vectors": _pack_weights(u_mat),
            "highlightedCoords": coords_hi,
        })

    worked_step = tr.build_worked_step(corpus=p.corpus, dim=p.dim, lr=0.15, seed=p.seed)

    return {
        "kind": "embeddings",
        "params": p.model_dump(),
        "corpus": p.corpus,
        "totalTokens": int(len(tokens)),
        "vocabSize": int(vocab.size),
        "parameterCount": int(model.parameter_count),
        "words": vocab.words,
        "counts": vocab.counts.tolist(),
        "highlightedIndices": highlighted_indices,
        "groups": groups_out,
        "presetAnalogies": PRESET_ANALOGIES[p.corpus],
        "scaleCounts": {
            "man": int(raw_counts.get("man", 0)),
            "woman": int(raw_counts.get("woman", 0)),
            "king": int(raw_counts.get("king", 0)),
            "queen": int(raw_counts.get("queen", 0)),
        },
        "snapshots": snapshots,
        "workedStep": worked_step,
    }
