"""
The same *Alice* text, vocabulary and test split as Lesson 06a
==============================================================

Lesson 06a already downloads and cleans Lewis Carroll's *Alice's Adventures in
Wonderland*, turns its 71 distinct characters into IDs (`CharVocab`), holds the
last 10% back as unseen test text, and scores a model on the same 160 windows of
40 characters. This file reuses that code instead of copying it, so the
Transformer here is measured on **exactly** the text the RNN and LSTM saw, and
the numbers in both lessons can be compared side by side.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LESSON_06A = os.path.join(os.path.dirname(HERE), "06a-recurrent-networks-1997")

# Append (not insert) so this lesson's own files win if a name is ever shared.
if LESSON_06A not in sys.path:
    sys.path.append(LESSON_06A)

from download_alice import DEFAULT_OUT as ALICE_PATH, ensure_alice  # noqa: E402
from rnn import CharVocab, bits_per_char, sample_subsequences  # noqa: E402
from train_char_rnn import load_alice_splits  # noqa: E402

# Lesson 06a's measured results on the same test windows (06a README, "What you'll see").
LESSON_06A_RESULTS = {
    "random": {"params": 0, "test_loss": 4.2627, "bpc": 6.15},
    "rnn": {"params": 13_319, "test_loss": 1.8212, "bpc": 2.63},
    "lstm": {"params": 39_431, "test_loss": 1.6408, "bpc": 2.37},
}


def evaluation_windows(eval_ids: np.ndarray, seq_len: int = 40, max_windows: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """The exact test windows Lesson 06a's `evaluate_corpus_loss` scores.

    Back-to-back windows of `seq_len` characters from the start of the unseen
    text; `Y` is `X` shifted by one character (the next-character targets).
    """
    n_seq = min(max_windows, (len(eval_ids) - 1) // seq_len)
    starts = np.arange(n_seq) * seq_len
    X = np.stack([eval_ids[s : s + seq_len] for s in starts])
    Y = np.stack([eval_ids[s + 1 : s + seq_len + 1] for s in starts])
    return X, Y


__all__ = [
    "ALICE_PATH",
    "CharVocab",
    "LESSON_06A",
    "LESSON_06A_RESULTS",
    "bits_per_char",
    "ensure_alice",
    "evaluation_windows",
    "load_alice_splits",
    "sample_subsequences",
]
