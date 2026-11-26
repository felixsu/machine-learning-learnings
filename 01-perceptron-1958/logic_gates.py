"""
The Perceptron's success... and its famous failure.

AND and OR are "linearly separable": you can draw ONE straight line that puts
all the 1s on one side and all the 0s on the other. The perceptron learns them.

XOR is not. No single straight line can separate it, so the perceptron never
stops making mistakes. Marvin Minsky and Seymour Papert made this limitation
famous in their 1969 book "Perceptrons". Funding for neural network research
dried up for over a decade afterwards.

Run:
    python3 logic_gates.py            # summary for AND, OR, XOR
    python3 logic_gates.py --trace    # also print every single learning step for AND
"""

import argparse
import os

from perceptron import Perceptron, load_csv

HERE = os.path.dirname(os.path.abspath(__file__))


def load_gate(name):
    rows = load_csv(os.path.join(HERE, "data", f"{name}.csv"))
    X = [[float(r["x1"]), float(r["x2"])] for r in rows]
    y = [int(r["label"]) for r in rows]
    return X, y


def trace_step(epoch, x, target, prediction, p):
    status = "ok   " if target == prediction else "WRONG -> update"
    print(f"   epoch {epoch:2d}  input={[int(v) for v in x]}  target={target}  "
          f"guess={prediction}  {status:<16} "
          f"w=[{p.weights[0]:+.0f}, {p.weights[1]:+.0f}]  b={p.bias:+.0f}")


def run_gate(name, epochs, trace):
    X, y = load_gate(name)
    # Weights start at zero and the learning rate is 1, so every number stays
    # a whole number (no floating-point rounding). That keeps the hand-worked
    # example in docs/HOW_IT_WORKS.md identical to the printed trace.
    model = Perceptron(n_inputs=2, learning_rate=1.0)
    model.weights = [0.0, 0.0]

    print(f"\n--- {name.upper()} " + "-" * 60)
    if trace:
        print(" Step-by-step learning (weights shown AFTER each example):")
    history = model.train(X, y, epochs=epochs, on_step=trace_step if trace else None)

    converged = history[-1] == 0
    print(f" Mistakes per epoch: {history}")
    print(f" Truth table learned:")
    print("    x1 x2 | expected  perceptron")
    for x, t in zip(X, y):
        p = model.predict(x)
        print(f"     {int(x[0])}  {int(x[1])} |    {t}          {p}   {'' if p == t else '<-- wrong'}")
    if converged:
        print(f" LEARNED in {len(history)} epochs. "
              f"Final w=[{model.weights[0]:+.0f}, {model.weights[1]:+.0f}] b={model.bias:+.0f}")
    else:
        print(f" FAILED: still making mistakes after {epochs} epochs. It never settles down,")
        print("         because no straight line can separate XOR's 1s from its 0s.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="store_true", help="print every learning step for AND")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    print("=" * 72)
    print(" Can a single perceptron learn basic logic?")
    print("=" * 72)
    run_gate("and", args.epochs, args.trace)
    run_gate("or", args.epochs, False)
    run_gate("xor", args.epochs, False)

    print("""
 Why XOR fails, as a picture (1 = 'X', 0 = 'o'):

        AND                 OR                  XOR
   x2                  x2                  x2
    1 | o   X           1 | X   X           1 | X   o
    0 | o   o           0 | o   X           0 | o   X
      +------ x1          +------ x1          +------ x1
        0   1               0   1               0   1

 AND / OR: one straight line can split the X's from the o's.
 XOR: the X's sit on opposite corners. Every possible line fails.
 The fix, found decades later: stack perceptrons in LAYERS (see docs).
""")


if __name__ == "__main__":
    main()
