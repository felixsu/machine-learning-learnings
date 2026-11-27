"""
Read a 28x28 ASCII drawing from `my_digit.txt` and ask the trained network
which digit (0..9) you drew.

Edit `my_digit.txt` in any text editor using '#' for ink and '.' or spaces for
background, then run:

    python3 predict_my_digit.py
    python3 predict_my_digit.py --file my_digit.txt
    python3 predict_my_digit.py --no-center   # skip MNIST centre-of-mass normalisation
"""

import argparse
import os
import numpy as np

from mnist_loader import ascii_digit, center_digit, load_mnist
from network import DigitNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "data", "trained_model.npz")

CHAR_BRIGHTNESS = {
    " ": 0.0,
    ".": 0.0,
    ":": 0.35,
    "-": 0.4,
    "+": 0.6,
    "*": 0.8,
    "#": 1.0,
    "@": 1.0,
}


def load_ascii_digit(path):
    with open(path, encoding="utf-8") as f:
        rows = [
            line.rstrip("\r\n")
            for line in f
            if line.strip() != "" and not line.lstrip().startswith(";")
        ]
    if len(rows) != 28:
        raise ValueError(f"{path}: expected 28 non-comment rows, found {len(rows)}")
    grid = np.zeros((28, 28), dtype=np.float64)
    for r, line in enumerate(rows):
        padded = (line + " " * 28)[:28]
        for c, ch in enumerate(padded):
            grid[r, c] = CHAR_BRIGHTNESS.get(ch, 1.0)
    return grid.reshape(784)


def load_or_train():
    if os.path.isfile(MODEL_PATH):
        return DigitNetwork.load(MODEL_PATH)
    (X_train, y_train), _ = load_mnist()
    print(" No saved model found at data/trained_model.npz — training default model first (~4s)...")
    net = DigitNetwork(784, 100, 10, learning_rate=0.5, seed=1)
    net.train(X_train, y_train, epochs=20, batch_size=64, shuffle_seed=1)
    net.save(MODEL_PATH)
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=os.path.join(HERE, "my_digit.txt"),
                        help="path to 28x28 ASCII digit file")
    parser.add_argument("--no-center", action="store_true",
                        help="feed raw pixels without centring (shows why CNNs are needed in Lesson 05!)")
    args = parser.parse_args()

    raw_pixels = load_ascii_digit(args.file)
    pixels = raw_pixels if args.no_center else center_digit(raw_pixels)

    net = load_or_train()
    _, probs = net.forward(pixels)
    guess = int(np.argmax(probs))

    print("=" * 74)
    print(f" Reading {os.path.relpath(args.file, HERE)} "
          f"({'raw grid' if args.no_center else 'centred to 20x20 box inside 28x28, like MNIST'})")
    print("=" * 74 + "\n")
    print(ascii_digit(pixels, indent="    ", wide=True, crop=0))

    print(f"\n Prediction: {guess}  (confidence {probs[guess]:.2%})\n")
    for d in range(10):
        p = float(probs[d])
        bar = "#" * int(round(p * 32))
        mark = " <-- top choice" if d == guess else ""
        print(f"   digit {d}: {p:6.2%} |{bar:<32s}|{mark}")
    print()


if __name__ == "__main__":
    main()
