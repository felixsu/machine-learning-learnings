"""
Generate Wonderland Text with the Tiny GPT
==========================================

Loads the trained checkpoint (`data/alice_gpt.pt`) and writes one character at a
time: the model reads the last `block_size` characters, predicts a probability
for each of the 71 possible next characters, and one is drawn. That character is
appended and the loop repeats. This is how ChatGPT and Claude write too, with
sub-word tokens instead of characters and vastly bigger models.

Dividing the logits by `temperature` before softmax controls the randomness, as
in Lesson 06a:
  * `temperature = 0.35` -> safe, repetitive, the most likely spellings
  * `temperature = 0.75` -> balanced Wonderland prose and dialogue
  * `temperature = 1.15` -> adventurous, invented words

Usage:
    python3 generate.py --prompt "Alice "
    python3 generate.py --compare-temperatures
    python3 generate.py --vs-lstm          # same prompt, same seed: 06a's LSTM vs this GPT
"""

from __future__ import annotations

import argparse
import os

import alice_data  # noqa: F401  (puts Lesson 06a on the import path)
from gpt import DEFAULT_CKPT, load_checkpoint, torch
from train_gpt import load_alice_splits, train_model

HERE = os.path.dirname(os.path.abspath(__file__))
LSTM_CKPT = os.path.join(alice_data.LESSON_06A, "data", "alice_lstm.npz")


def ensure_checkpoint(path: str = DEFAULT_CKPT):
    if os.path.isfile(path):
        model, vocab, _ = load_checkpoint(path)
        return model, vocab
    print(f"No checkpoint at {os.path.relpath(path, HERE)} yet -- training the default tiny GPT first...")
    _, vocab, train_ids, test_ids = load_alice_splits()
    model, history = train_model(vocab, train_ids, test_ids)
    model.save(path, vocab, extra={"history": history})
    return model, vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample Wonderland text from the trained tiny GPT.")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT, help="path to a saved .pt checkpoint")
    parser.add_argument("--prompt", default="Alice ", help="text to start from")
    parser.add_argument("--length", type=int, default=220, help="number of characters to generate")
    parser.add_argument("--temperature", type=float, default=0.75, help="softmax temperature (default 0.75)")
    parser.add_argument("--compare-temperatures", action="store_true", help="compare T = 0.35, 0.75 and 1.15")
    parser.add_argument("--vs-lstm", action="store_true", help="also sample Lesson 06a's LSTM with the same settings")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    model, vocab = ensure_checkpoint(args.checkpoint)
    if args.compare_temperatures:
        for temp, desc in [
            (0.35, "conservative / high-probability paths"),
            (0.75, "balanced Wonderland voice"),
            (1.15, "creative / high-entropy surprises"),
        ]:
            print(f"=== Temperature {temp:.2f} ({desc}) ===")
            print(model.generate(vocab, args.prompt, length=args.length, temperature=temp, seed=args.seed))
            print()
        return

    if args.vs_lstm:
        from rnn import load_checkpoint as load_lstm

        if not os.path.isfile(LSTM_CKPT):
            print("Lesson 06a's LSTM checkpoint is missing. Train it first:\n"
                  "    cd ../06a-recurrent-networks-1997 && python3 train_char_rnn.py\n")
        else:
            lstm, lstm_vocab = load_lstm(LSTM_CKPT)
            if lstm.n_hidden != 64:
                print(f"Note: 06a's checkpoint has hidden={lstm.n_hidden} (an exercise run?), not the default 64.\n"
                      "For a fair comparison retrain it: cd ../06a-recurrent-networks-1997 && python3 train_char_rnn.py\n")
            print(f"=== Lesson 06a CharLSTM ({lstm.parameter_count:,} weights), T = {args.temperature:.2f} ===")
            print(lstm.sample(lstm_vocab, seed_text=args.prompt, length=args.length,
                              temperature=args.temperature, seed=args.seed))
            print()
        print(f"=== Lesson 06c tiny GPT ({model.parameter_count:,} weights), T = {args.temperature:.2f} ===")
    print(model.generate(vocab, args.prompt, length=args.length, temperature=args.temperature, seed=args.seed))


if __name__ == "__main__":
    main()
