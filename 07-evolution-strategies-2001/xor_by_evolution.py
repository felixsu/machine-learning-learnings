"""
Step 3 of the lesson: train Lesson 02's XOR network by EVOLUTION instead of backpropagation.

Same network (Lesson 02's NeuralNetwork class, imported from its own file),
same 2 hidden sigmoid neurons, same squared-error loss, same starting weights
(seed 1). Only the way the 9 weights are found changes:

  backprop:   compute the exact downhill direction from every labelled example
  sep-CMA-ES: try 12 noisy copies of the 9 weights, keep what scores best

Then a twist: score the network by ACCURACY (how many of the 4 answers are
right). Backpropagation can't use that at all: accuracy jumps in steps, so its
slope is 0 almost everywhere. ES can use any score... but does it work?

Run:
    python3 xor_by_evolution.py
    python3 xor_by_evolution.py --seed 3     # ES noise seed
"""

import argparse
import importlib.util
import os

import numpy as np

import es

HERE = os.path.dirname(os.path.abspath(__file__))
LESSON_02 = os.path.join(HERE, "..", "02-multilayer-backprop-1986")


def load_lesson_02():
    """Import ../02-multilayer-backprop-1986/mlp.py by path (folders starting with digits aren't packages)."""
    spec = importlib.util.spec_from_file_location("mlp_lesson02", os.path.join(LESSON_02, "mlp.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mlp = load_lesson_02()
X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
Y = [0, 1, 1, 0]


def get_flat(net):
    """The network's 9 weights as one flat vector: w_hidden (2x2), b_hidden, w_out, b_out."""
    return np.array([w for row in net.w_hidden for w in row] + net.b_hidden + net.w_out + [net.b_out])


def set_flat(net, theta):
    net.w_hidden = [list(theta[0:2]), list(theta[2:4])]
    net.b_hidden = list(theta[4:6])
    net.w_out = list(theta[6:8])
    net.b_out = float(theta[8])


def loss(net):
    """Lesson 02's loss: 0.5 * (out - target)^2, averaged over the 4 examples."""
    return sum(0.5 * (net.forward(x)[1] - t) ** 2 for x, t in zip(X, Y)) / len(X)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="ES noise seed")
    parser.add_argument("--target", type=float, default=0.01, help="stop counting when loss < target")
    args = parser.parse_args()

    # --- 1. Backpropagation, exactly Lesson 02's train_xor.py defaults (seed 1, lr 1.0) ---
    net = mlp.NeuralNetwork(2, 2, learning_rate=1.0, seed=1)
    start = get_flat(net)
    print(f"Lesson 02's XOR network: 2 -> 2 -> 1 sigmoid, 9 weights, starting loss {loss(net):.4f}\n")
    history = net.train(X, Y, epochs=5000)
    epoch = next(i + 1 for i, value in enumerate(history) if value < args.target)
    print("1. Backpropagation (lr 1.0)")
    print(f"   loss < {args.target} after {epoch} epochs = {epoch * 4} forward + {epoch * 4} backward passes")
    print(f"   accuracy {net.accuracy(X, Y):.0%}\n")

    # --- 2. sep-CMA-ES on the same loss, from the same starting weights ---
    net = mlp.NeuralNetwork(2, 2, learning_rate=1.0, seed=1)

    def neg_loss(candidates):
        scores = []
        for theta in candidates:
            set_flat(net, theta)
            scores.append(-loss(net))
        return scores

    opt = es.SepCMAES(start, sigma=0.5, popsize=12, seed=args.seed)
    reached = []
    es.optimise(opt, neg_loss, 200,
                lambda o, c, s: reached.append(o.evaluations) if not reached and -o.best[1] < args.target else None)
    set_flat(net, opt.best[0])
    print("2. sep-CMA-ES on the same loss (12 copies per generation)")
    print(f"   loss < {args.target} after {reached[0]} scores = {reached[0] * 4} forward passes, no backward passes")
    print(f"   accuracy {net.accuracy(X, Y):.0%}\n")

    # --- 3. sep-CMA-ES on accuracy: a score with no slope ---
    def accuracy(candidates):
        scores = []
        for theta in candidates:
            set_flat(net, theta)
            scores.append(net.accuracy(X, Y))
        return scores

    opt = es.SepCMAES(start, sigma=0.5, popsize=12, seed=args.seed)
    seen = []
    es.optimise(opt, accuracy, 100, lambda o, c, s: seen.append(o.best[1]))
    set_flat(net, start)
    print("3. sep-CMA-ES on ACCURACY instead of loss (1,200 scores)")
    print(f"   starting accuracy {net.accuracy(X, Y):.0%}, best accuracy found {max(seen):.0%}")
    print(f"   sigma ended at {opt.sigma:.3g}")
    print("""
  1 vs 2: on 9 weights, ES is about as cheap as backprop. That changes with size: a
          backward pass gives the direction for every weight at once, ES has to
          discover it from samples (see train_valley.py --scaling).
  3:      accuracy only takes the values 0, 25, 50, 75 or 100%. Most noisy copies
          score exactly the same as the mean, so the ranking is a coin toss and ES
          drifts on a flat plateau. A score must say "a little better", not just
          "right or wrong". That's why the racing car is scored on HOW FAR it got
          around the lap, not just whether it finished.""")


if __name__ == "__main__":
    main()
