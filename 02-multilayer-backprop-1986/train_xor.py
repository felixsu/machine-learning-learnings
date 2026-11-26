"""
Step 2 of the lesson: let a neural network LEARN XOR by itself, using
backpropagation, the algorithm that ended the "AI winter".

Run:
    python3 train_xor.py                 # the main experiment
    python3 train_xor.py --trace         # print the very first learning step in full detail
    python3 train_xor.py --hidden 3      # more hidden neurons
    python3 train_xor.py --seed 2        # a different random start (some get stuck!)
    python3 train_xor.py --survey        # try 50 random starts for 2, 3 and 4 hidden neurons
"""

import argparse
import os

from mlp import NeuralNetwork, SigmoidNeuron, load_csv, ascii_heatmap

HERE = os.path.dirname(os.path.abspath(__file__))

# All 16 possible logic functions of two inputs, keyed by their truth table
# for inputs (0,0), (0,1), (1,0), (1,1). Used to describe what each hidden
# neuron taught itself.
GATES = {
    (0, 0, 0, 0): "always 0",      (1, 1, 1, 1): "always 1",
    (0, 0, 0, 1): "AND",           (1, 1, 1, 0): "NAND",
    (0, 1, 1, 1): "OR",            (1, 0, 0, 0): "NOR",
    (0, 1, 1, 0): "XOR",           (1, 0, 0, 1): "XNOR",
    (0, 0, 1, 1): "x1",            (1, 1, 0, 0): "NOT x1",
    (0, 1, 0, 1): "x2",            (1, 0, 1, 0): "NOT x2",
    (0, 0, 1, 0): "x1 AND NOT x2", (1, 1, 0, 1): "x2 OR NOT x1",
    (0, 1, 0, 0): "x2 AND NOT x1", (1, 0, 1, 1): "x1 OR NOT x2",
}


def load_xor():
    rows = load_csv(os.path.join(HERE, "data", "xor.csv"))
    return ([[float(r["x1"]), float(r["x2"])] for r in rows],
            [int(r["label"]) for r in rows])


def fmt(v):
    return f"{v:+.4f}"


def linear(terms, bias):
    """Write w1*a + w2*b + bias with clean signs, e.g. '-0.7313*0 + 0.6949*0 - 0.0091'."""
    parts = []
    for k, (w, v) in enumerate(terms):
        sign = "-" if w < 0 else ("" if k == 0 else "+")
        parts.append(f"{sign}{' ' if k and sign else ''}{abs(w):.4f}*{v}")
    parts.append(f"{'-' if bias < 0 else '+'} {abs(bias):.4f}")
    return " ".join(parts)


def print_trace(net, x, target):
    """Show every number in one forward + backward pass."""
    lr = net.learning_rate
    print("\n" + "=" * 72)
    print(f" TRACE: the very first learning step  (input {[int(v) for v in x]}, target {target}, lr {lr})")
    print("=" * 72)
    print(" Starting (random) weights:")
    for j, (w, b) in enumerate(zip(net.w_hidden, net.b_hidden), start=1):
        print(f"   hidden h{j}: w = [{fmt(w[0])}, {fmt(w[1])}]   b = {fmt(b)}")
    print(f"   output   : w = [{', '.join(fmt(w) for w in net.w_out)}]   b = {fmt(net.b_out)}")

    old_w_out = list(net.w_out)
    old_b_out = net.b_out
    old_w_hidden = [list(w) for w in net.w_hidden]
    old_b_hidden = list(net.b_hidden)

    info = net.train_step(x, target)
    h, out = info["hidden"], info["out"]

    print("\n 1) FORWARD PASS")
    for j in range(len(h)):
        w, b = old_w_hidden[j], old_b_hidden[j]
        z = w[0] * x[0] + w[1] * x[1] + b
        print(f"   h{j + 1} = sigmoid({linear([(w[0], f'{x[0]:.0f}'), (w[1], f'{x[1]:.0f}')], b)})"
              f" = sigmoid({z:.4f}) = {h[j]:.4f}")
    z_out = sum(w * hj for w, hj in zip(old_w_out, h)) + old_b_out
    terms = linear([(w, f"{hj:.4f}") for w, hj in zip(old_w_out, h)], old_b_out)
    print(f"   out = sigmoid({terms}) = sigmoid({z_out:.4f}) = {out:.4f}")

    print("\n 2) HOW WRONG?")
    print(f"   loss = 0.5 * (out - target)^2 = 0.5 * ({out:.4f} - {target})^2 = {info['loss']:.4f}")

    print("\n 3) BLAME AT THE OUTPUT")
    print(f"   delta_out = (out - target) * out * (1 - out)")
    print(f"             = ({out:.4f} - {target}) * {out:.4f} * {1 - out:.4f} = {fmt(info['delta_out'])}")

    print("\n 4) PASS THE BLAME BACK TO EACH HIDDEN NEURON")
    for j, d in enumerate(info["delta_hidden"]):
        print(f"   delta_h{j + 1} = delta_out * w_out{j + 1} * h{j + 1} * (1 - h{j + 1})"
              f" = {fmt(info['delta_out'])} * {fmt(old_w_out[j])} * {h[j]:.4f} * {1 - h[j]:.4f} = {fmt(d)}")

    print("\n 5) UPDATE EVERY WEIGHT:  new = old - lr * delta * incoming signal")
    for j in range(len(h)):
        print(f"   w_out{j + 1}: {fmt(old_w_out[j])} - {lr} * {fmt(info['delta_out'])} * {h[j]:.4f}"
              f" = {fmt(net.w_out[j])}")
    print(f"   b_out : {fmt(old_b_out)} - {lr} * {fmt(info['delta_out'])} * 1      = {fmt(net.b_out)}")
    for j in range(len(h)):
        for i in range(len(x)):
            print(f"   w_h{j + 1}[{i + 1}]: {fmt(old_w_hidden[j][i])} - {lr} * {fmt(info['delta_hidden'][j])}"
                  f" * {x[i]:.0f} = {fmt(net.w_hidden[j][i])}")
        print(f"   b_h{j + 1}  : {fmt(old_b_hidden[j])} - {lr} * {fmt(info['delta_hidden'][j])} * 1 = {fmt(net.b_hidden[j])}")

    _, new_out = net.forward(x)
    print(f"\n 6) RESULT: for this same input the output moved {out:.4f} -> {new_out:.4f}"
          f"  (target is {target}, so it moved the right way)")


def survey(lr, epochs):
    X, y = load_xor()
    print(f"\n Trying 50 different random starting weights (lr={lr}, {epochs} epochs each)...\n")
    for hidden in (2, 3, 4):
        solved = sum(
            1 for seed in range(50)
            if (lambda n: (n.train(X, y, epochs), n.accuracy(X, y))[1])(
                NeuralNetwork(2, hidden, lr, seed)) == 1.0)
        print(f"   {hidden} hidden neurons: solved XOR in {solved}/50 runs  {'#' * solved}")
    print("\n Runs that fail got stuck in a 'local minimum': a valley that isn't the deepest one.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, default=2, help="number of hidden neurons")
    parser.add_argument("--lr", type=float, default=1.0, help="learning rate")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1, help="random starting weights")
    parser.add_argument("--trace", action="store_true", help="print the first step in full detail")
    parser.add_argument("--survey", action="store_true", help="run 50 seeds for 2/3/4 hidden neurons")
    args = parser.parse_args()

    if args.survey:
        survey(args.lr, args.epochs)
        return

    X, y = load_xor()
    print("=" * 72)
    print(" Can a network LEARN XOR by itself?  (backpropagation, 1986)")
    print("=" * 72)

    # ---- Part A: a single smooth neuron (no hidden layer) -----------------
    single = SigmoidNeuron(2, learning_rate=args.lr, seed=args.seed)
    single.train(X, y, epochs=args.epochs)
    print(f"\n A) One sigmoid neuron, NO hidden layer, {args.epochs} epochs:")
    for x, t in zip(X, y):
        print(f"     input {[int(v) for v in x]} -> output {single.forward(x):.3f}   (should be {t})")
    print(f"     accuracy {single.accuracy(X, y):.0%}. It gives up and answers ~0.5 for everything,")
    print("     because one straight line can't separate XOR, smooth output or not.")

    # ---- Part B: a network with a hidden layer ----------------------------
    net = NeuralNetwork(2, args.hidden, learning_rate=args.lr, seed=args.seed)
    if args.trace:
        print_trace(net, X[0], y[0])
        net = NeuralNetwork(2, args.hidden, learning_rate=args.lr, seed=args.seed)  # restart cleanly

    print(f"\n B) Network with {args.hidden} hidden neurons (2 inputs -> {args.hidden} hidden -> 1 output)")
    checkpoints = {1, 10, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, args.epochs}

    print("\n    epoch |   loss  | (loss = average of 0.5*(output-target)^2, lower is better)")

    def report(epoch, loss):
        if epoch in checkpoints:
            print(f"    {epoch:5d} | {loss:.4f} | {'#' * int(round(loss * 400))}")

    net.train(X, y, epochs=args.epochs, on_epoch=report)

    print("\n    Predictions after training:")
    for x, t in zip(X, y):
        _, out = net.forward(x)
        print(f"     input {[int(v) for v in x]} -> output {out:.3f} -> {1 if out >= 0.5 else 0}"
              f"   (should be {t}) {'ok' if (out >= 0.5) == t else 'WRONG'}")
    acc = net.accuracy(X, y)
    print(f"    accuracy {acc:.0%}")
    if acc < 1:
        print("    It got STUCK. Try another --seed or more --hidden neurons (see docs: local minima).")

    # ---- Part C: what did the hidden neurons learn? -----------------------
    print("\n C) What did each hidden neuron teach itself?  (nobody told it!)")
    print("     input   " + "".join(f"   h{j + 1}   " for j in range(args.hidden)))
    table = []
    for x in X:
        h, _ = net.forward(x)
        table.append(h)
        print(f"     {[int(v) for v in x]}  " + "".join(f"  {v:.3f} " for v in h))
    for j in range(args.hidden):
        truth = tuple(1 if table[k][j] >= 0.5 else 0 for k in range(4))
        print(f"     h{j + 1} behaves like: {GATES[truth]}")
    print("     The output neuron then combines these simple 'features' into XOR.")

    # ---- Part D: picture of the learned function ---------------------------
    print("\n D) The network's output over the whole input plane (not just the 4 corners):")
    print("    ' ' near 0   '.' leaning 0   ':' leaning 1   '#' near 1     o = XOR 0, X = XOR 1\n")
    print(ascii_heatmap(lambda p: net.forward(p)[1], X, y, (-0.5, 1.5), (-0.5, 1.5)))
    print("    Each hidden neuron contributes one line, so the plane is cut by TWO lines")
    print("    into a diagonal band plus two outer areas, with the 0s and 1s on different")
    print("    sides. A single perceptron can only cut the plane in half along ONE line.\n")


if __name__ == "__main__":
    main()
