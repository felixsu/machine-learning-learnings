"""
Step 3 of the lesson: a shape no straight line can separate. Is a point
inside the circle or outside?

Compares a single neuron (one straight line) with a network that has a hidden
layer, and draws what each one learned.

Run:
    python3 train_circle.py
    python3 train_circle.py --hidden 3     # only 3 lines to build a "circle" from
    python3 train_circle.py --hidden 12 --epochs 2000
"""

import argparse
import os
import random

from mlp import NeuralNetwork, SigmoidNeuron, load_csv, ascii_heatmap

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, default=6, help="number of hidden neurons")
    parser.add_argument("--lr", type=float, default=0.5, help="learning rate")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1, help="random starting weights")
    args = parser.parse_args()

    # ---- Load and split: 240 points to learn from, 60 hidden for the test ----
    rows = load_csv(os.path.join(HERE, "data", "circle.csv"))
    X = [[float(r["x"]), float(r["y"])] for r in rows]
    y = [int(r["label"]) for r in rows]
    idx = list(range(len(X)))
    random.Random(42).shuffle(idx)
    cut = int(len(idx) * 0.8)
    X_train, y_train = [X[i] for i in idx[:cut]], [y[i] for i in idx[:cut]]
    X_test, y_test = [X[i] for i in idx[cut:]], [y[i] for i in idx[cut:]]

    outside_share = y_test.count(0) / len(y_test)

    print("=" * 72)
    print(" Inside or outside the circle?  A curved boundary needs a hidden layer.")
    print("=" * 72)
    print(f" {len(X_train)} training points, {len(X_test)} test points (never seen during training)")
    print(f" Lazy baseline: always answering 'outside' is right {outside_share:.0%} of the time on the test set.")

    legend = ("    ' ' near 0 (outside)  '.' leaning 0  ':' leaning 1  '#' near 1 (inside)\n"
              "    o = real point outside, X = real point inside\n")

    # ---- A: single neuron ------------------------------------------------
    single = SigmoidNeuron(2, learning_rate=args.lr, seed=args.seed)
    single.train(X_train, y_train, epochs=300, shuffle_seed=args.seed)
    print(f"\n A) ONE neuron (no hidden layer): test accuracy {single.accuracy(X_test, y_test):.0%}")
    print("    It can only draw one straight line, which is useless for a circle.\n")
    print(legend)
    print(ascii_heatmap(single.forward, X_train, y_train, (-1, 1), (-1, 1)))

    # ---- B: network with a hidden layer ------------------------------------
    net = NeuralNetwork(2, args.hidden, learning_rate=args.lr, seed=args.seed)
    print(f"\n B) Network with {args.hidden} hidden neurons, training for {args.epochs} epochs...")
    checkpoints = {1, 10, 50, 100, 200, 500, args.epochs}
    print("\n    epoch |  loss  |")

    def report(epoch, loss):
        if epoch in checkpoints:
            print(f"    {epoch:5d} | {loss:.4f} | {'#' * int(round(loss * 400))}")

    net.train(X_train, y_train, epochs=args.epochs, shuffle_seed=args.seed, on_epoch=report)

    train_acc = net.accuracy(X_train, y_train)
    test_acc = net.accuracy(X_test, y_test)
    print(f"\n    training accuracy {train_acc:.0%}   test accuracy {test_acc:.0%}  (baseline {outside_share:.0%})\n")
    print(legend)
    print(ascii_heatmap(lambda p: net.forward(p)[1], X_train, y_train, (-1, 1), (-1, 1)))
    print(f"""
    Nobody told the network "circle". Each of the {args.hidden} hidden neurons learned one
    straight line, and the output neuron combined them into a closed, roundish
    region. More hidden neurons = more lines = a smoother circle.

    Misclassified test points:""")
    wrong = [(x, t) for x, t in zip(X_test, y_test) if net.predict(x) != t]
    for x, t in wrong:
        dist = (x[0] ** 2 + x[1] ** 2) ** 0.5
        print(f"     ({x[0]:+.3f}, {x[1]:+.3f})  distance from centre {dist:.3f}"
              f"  (circle edge is 0.700)  truly {'inside' if t else 'outside'}")
    if not wrong:
        print("     none!")
    print()


if __name__ == "__main__":
    main()
