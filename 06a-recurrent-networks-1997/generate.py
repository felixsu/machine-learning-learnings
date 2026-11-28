"""
Generate Wonderland Text with Temperature Control
=================================================

Loads the trained checkpoint (`data/alice_lstm.npz`) and samples one character
at a time, feeding each chosen character right back in as the next time step's
input.

Dividing output logits by `temperature` before softmax controls randomness:
  * `temperature = 0.35` -> conservative, repetitive, safe spellings
  * `temperature = 0.75` -> balanced Wonderland prose and dialogue
  * `temperature = 1.15` -> adventurous, Carroll-style coined words!

Usage:
    python3 generate.py --prompt "Alice "
    python3 generate.py --prompt '"What a curious ' --temperature 0.7
    python3 generate.py --compare-temperatures
"""

from __future__ import annotations

import argparse
import os

from rnn import load_checkpoint
from train_char_rnn import DEFAULT_CKPT, load_alice_splits, train_model

HERE = os.path.dirname(os.path.abspath(__file__))


def ensure_checkpoint(ckpt_path: str = DEFAULT_CKPT):
    if os.path.isfile(ckpt_path):
        return load_checkpoint(ckpt_path)
    print(f"No checkpoint at {ckpt_path} yet -- training default 64-unit CharLSTM first...")
    _, vocab, train_ids, test_ids = load_alice_splits()
    model, _ = train_model("lstm", vocab, train_ids, test_ids, quiet=False)
    model.save(ckpt_path, vocab)
    return model, vocab


def main():
    parser = argparse.ArgumentParser(description="Sample Wonderland text from a trained CharLSTM.")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT, help="Path to saved .npz checkpoint")
    parser.add_argument("--prompt", default="Alice ", help="Seed characters to warm up hidden state")
    parser.add_argument("--length", type=int, default=220, help="Number of characters to generate")
    parser.add_argument("--temperature", type=float, default=0.75, help="Softmax temperature (default: 0.75)")
    parser.add_argument("--compare-temperatures", action="store_true", help="Compare T=0.35, 0.75, and 1.15")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    model, vocab = ensure_checkpoint(args.checkpoint)
    if args.compare_temperatures:
        for temp, desc in [
            (0.35, "conservative / high-probability paths"),
            (0.75, "balanced Wonderland voice"),
            (1.15, "creative / high-entropy surprises"),
        ]:
            print(f"=== Temperature {temp:.2f} ({desc}) ===")
            print(model.sample(vocab, seed_text=args.prompt, length=args.length, temperature=temp, seed=args.seed))
            print()
    else:
        print(model.sample(vocab, seed_text=args.prompt, length=args.length, temperature=args.temperature, seed=args.seed))


if __name__ == "__main__":
    main()
