"""
Teach a Perceptron to tell two kinds of iris flowers apart.

Dataset: Ronald Fisher's Iris data (1936), collected by botanist Edgar
Anderson. We use the 100 flowers of two species: setosa and versicolor.

Nobody tells the program any rule like "setosa has short petals".
It works that out by itself, purely from examples.

Run:
    python3 train_iris.py
    python3 train_iris.py --features petal_length petal_width
    python3 train_iris.py --lr 0.01 --epochs 20 --seed 7
"""

import argparse
import os
import random

from perceptron import Perceptron, load_csv, ascii_bar

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "iris_setosa_versicolor.csv")
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABELS = {"setosa": 0, "versicolor": 1}
NAMES = {0: "setosa", 1: "versicolor"}


def ascii_plot(model, X, y, fx, fy, width=64, height=20):
    """Draw the data points and the region each side of the learned line."""
    xs = [p[0] for p in X]
    ys = [p[1] for p in X]
    x_min, x_max = min(xs) - 0.3, max(xs) + 0.3
    y_min, y_max = min(ys) - 0.3, max(ys) + 0.3

    def to_col(v):
        return int((v - x_min) / (x_max - x_min) * (width - 1))

    def to_row(v):
        return int((y_max - v) / (y_max - y_min) * (height - 1))

    # Background: what would the perceptron predict at each spot on the grid?
    grid = []
    for r in range(height):
        row = []
        for c in range(width):
            px = x_min + c / (width - 1) * (x_max - x_min)
            py = y_max - r / (height - 1) * (y_max - y_min)
            row.append("." if model.predict([px, py]) == 0 else " ")
        grid.append(row)

    # Foreground: the real flowers.
    for (px, py), label in zip(X, y):
        grid[to_row(py)][to_col(px)] = "S" if label == 0 else "V"

    print(f"\n  {fy} (vertical)  vs  {fx} (horizontal)")
    print(f"  S = setosa   V = versicolor   '.' = region the perceptron calls setosa\n")
    print(f"  {y_max:4.1f} +" + "-" * width + "+")
    for row in grid:
        print("       |" + "".join(row) + "|")
    print(f"  {y_min:4.1f} +" + "-" * width + "+")
    print(f"        {x_min:<6.1f}{' ' * (width - 12)}{x_max:>6.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", nargs=2, default=["sepal_length", "petal_length"],
                        choices=FEATURES, help="which two measurements to learn from")
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate")
    parser.add_argument("--epochs", type=int, default=50, help="max passes over the data")
    parser.add_argument("--seed", type=int, default=42, help="random seed (for repeatable runs)")
    args = parser.parse_args()
    fx, fy = args.features

    # ---- 1. Load the data ------------------------------------------------
    rows = load_csv(DATA)
    X = [[float(r[fx]), float(r[fy])] for r in rows]
    y = [LABELS[r["species"]] for r in rows]

    # ---- 2. Shuffle and split: 80% to learn from, 20% kept hidden for a test
    rng = random.Random(args.seed)
    idx = list(range(len(X)))
    rng.shuffle(idx)
    cut = int(len(idx) * 0.8)
    train_idx, test_idx = idx[:cut], idx[cut:]
    X_train, y_train = [X[i] for i in train_idx], [y[i] for i in train_idx]
    X_test, y_test = [X[i] for i in test_idx], [y[i] for i in test_idx]

    print("=" * 72)
    print(" THE PERCEPTRON (Rosenblatt, 1958) learns to classify iris flowers")
    print("=" * 72)
    print(f" Features used : {fx}, {fy}")
    print(f" Training set  : {len(X_train)} flowers   Test set: {len(X_test)} flowers (never seen in training)")
    print(f" Learning rate : {args.lr}")

    # ---- 3. Train ----------------------------------------------------------
    model = Perceptron(n_inputs=2, learning_rate=args.lr, seed=args.seed)
    print(f"\n Before training: weights={[round(w, 3) for w in model.weights]} "
          f"bias={model.bias:.3f}  test accuracy={model.accuracy(X_test, y_test):.0%}")

    history = model.train(X_train, y_train, epochs=args.epochs)

    print("\n Mistakes per epoch (each epoch = one pass over the training flowers):")
    for epoch, m in enumerate(history, start=1):
        print(f"   epoch {epoch:3d} | {m:3d} | {ascii_bar(m)}")

    if history[-1] == 0:
        print(f"\n Converged after {len(history)} epochs: zero mistakes on the training set.")
    else:
        print(f"\n Did not reach zero mistakes within {args.epochs} epochs.")

    # ---- 4. What did it learn? -------------------------------------------
    w1, w2 = model.weights
    b = model.bias
    print("\n Learned 'knowledge' (this is ALL the perceptron knows):")
    print(f"   weight for {fx:<13}= {w1:+.3f}")
    print(f"   weight for {fy:<13}= {w2:+.3f}")
    print(f"   bias                    = {b:+.3f}")
    print(f"\n Decision rule: say 'versicolor' if  "
          f"{w1:+.2f}*{fx} {w2:+.2f}*{fy} {b:+.2f} >= 0")
    if w2 != 0:
        print(f" Same thing as a line:  {fy} = {-w1 / w2:+.3f} * {fx} {-b / w2:+.3f}")

    # ---- 5. Test on flowers it has never seen ------------------------------
    acc = model.accuracy(X_test, y_test)
    print(f"\n Accuracy on the {len(X_test)} hidden test flowers: {acc:.0%}")

    ascii_plot(model, X, y, fx, fy)

    # ---- 6. Use it -------------------------------------------------------
    print("\n Asking the trained perceptron about a few test flowers:")
    for x, t in list(zip(X_test, y_test))[:6]:
        p = model.predict(x)
        mark = "correct" if p == t else "WRONG"
        print(f"   {fx}={x[0]:.1f}, {fy}={x[1]:.1f}  ->  predicted {NAMES[p]:<10} "
              f"(actually {NAMES[t]}) {mark}")
    print()


if __name__ == "__main__":
    main()
