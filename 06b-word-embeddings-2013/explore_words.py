"""
Explore Learned Word Vectors: Nearest Neighbours, Cosine & Analogies
====================================================================

Loads a trained Skip-Gram `.npz` checkpoint (`alice` or `royal`) and lets you
query cosine similarities, dense vector coordinates vs one-hot zeros, nearest
neighbours, and `a : b :: c : ?` vector arithmetic from the command line.

Usage:
    python3 explore_words.py --word alice
    python3 explore_words.py --corpus royal --analogy man king woman
    python3 explore_words.py --corpus alice --pair hatter hare
"""

from __future__ import annotations

import argparse
from collections import Counter
import os

from train_embeddings import ALICE_CKPT, ROYAL_CKPT, train_word2vec
from word2vec import SkipGramWord2Vec, tokenize


HERE = os.path.dirname(os.path.abspath(__file__))
# Retrain when any of these is newer than the checkpoint, so queries never use
# vectors from an older version of the training code.
SOURCE_FILES = [os.path.join(HERE, name) for name in ("word2vec.py", "train_embeddings.py")]


def checkpoint_is_fresh(ckpt: str) -> bool:
    if not os.path.isfile(ckpt):
        return False
    ckpt_time = os.path.getmtime(ckpt)
    return all(os.path.getmtime(src) <= ckpt_time for src in SOURCE_FILES if os.path.isfile(src))


def load_or_train(corpus: str):
    ckpt = ALICE_CKPT if corpus == "alice" else ROYAL_CKPT
    if checkpoint_is_fresh(ckpt):
        return SkipGramWord2Vec.load(ckpt)
    if os.path.isfile(ckpt):
        print(f"Checkpoint {os.path.basename(ckpt)} is older than the training code; retraining...")
    model, vocab, _ = train_word2vec(corpus, quiet=False)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    model.save(ckpt, vocab)
    return model, vocab


def main():
    parser = argparse.ArgumentParser(description="Query learned Skip-Gram word embeddings.")
    parser.add_argument("--corpus", choices=["alice", "royal"], default="alice", help="Which trained vocabulary to query")
    parser.add_argument("--word", default=None, help="Show dense vector preview and nearest neighbours for WORD")
    parser.add_argument("--pair", nargs=2, metavar=("W1", "W2"), default=None, help="Compare cosine similarity of two words")
    parser.add_argument("--analogy", nargs=3, metavar=("A", "B", "C"), default=None, help="Solve A is to B as C is to ?")
    parser.add_argument("--top-k", type=int, default=6, help="Number of neighbours/candidates to show")
    args = parser.parse_args()

    model, vocab = load_or_train(args.corpus)
    u = model.unit_embeddings()

    asked = [args.word] if args.word else []
    asked += list(args.pair or []) + list(args.analogy or [])
    missing = [w.lower() for w in asked if w.lower() not in vocab.word_to_ix]
    if missing:
        corpus_file = "../06a-recurrent-networks-1997/data/alice.txt" if args.corpus == "alice" else "data/royal_kingdom.txt"
        with open(corpus_file if os.path.isabs(corpus_file) else os.path.join(os.path.dirname(os.path.abspath(__file__)), corpus_file), encoding="utf-8") as f:
            raw_counts = Counter(tokenize(f.read()))
        for w in missing:
            print(
                f"{w!r} is not in the {args.corpus} vocabulary: it appears only {raw_counts.get(w, 0)} time(s) "
                f"in the corpus, below the minimum count needed to learn a reliable vector."
            )
        return

    if args.word:
        w = args.word.lower()
        idx = vocab.word_to_ix[w]
        vec = u[idx]
        preview = ", ".join(f"{v:+.3f}" for v in vec[:8])
        print(f"Word {w!r} (id #{idx} of {vocab.size}, count={int(vocab.counts[idx])}):")
        print(f"  One-hot vector : {vocab.size} numbers (one 1.0 and {vocab.size - 1} zeros -> dot with any other word = 0.0000)")
        print(f"  Dense vector   : {model.dim} numbers [{preview}, ...]")
        print(f"  Top {args.top_k} nearest neighbours by cosine similarity:")
        for rank, (nbr, sim) in enumerate(model.nearest_neighbors(vocab, w, top_k=args.top_k), start=1):
            bar = "#" * max(1, int(round(max(0.0, sim) * 20)))
            print(f"    {rank}. {nbr:<12} cos = {sim:+.4f}  {bar}")
        print()

    if args.pair:
        w1, w2 = args.pair[0].lower(), args.pair[1].lower()
        sim = model.cosine_similarity(vocab, w1, w2)
        print(f"Cosine({w1!r}, {w2!r}) on {args.corpus}: {sim:+.4f}  (one-hot dot product = 0.0000)\n")

    if args.analogy:
        a, b, c = [x.lower() for x in args.analogy]
        print(f"Analogy on {args.corpus}: {a!r} is to {b!r} as {c!r} is to ?  (query = vec({b}) - vec({a}) + vec({c}))")
        for rank, (cand, sim) in enumerate(model.analogy(vocab, a, b, c, top_k=args.top_k), start=1):
            print(f"  {rank}. {cand:<12} cos = {sim:+.4f}")

    if not (args.word or args.pair or args.analogy):
        default_w = "alice" if args.corpus == "alice" else "king"
        for rank, (nbr, sim) in enumerate(model.nearest_neighbors(vocab, default_w, top_k=args.top_k), start=1):
            print(f"  {rank}. {nbr:<12} cos = {sim:+.4f}")


if __name__ == "__main__":
    main()
