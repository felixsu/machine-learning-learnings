"""
The Perceptron — Frank Rosenblatt, 1958
=======================================

One of the first machines that could LEARN from examples, rather than being
told the rules by a programmer.

This file is written in plain Python (no numpy, no ML libraries) so every
single step of the algorithm is visible. It mirrors what Rosenblatt's
"Mark I Perceptron" did in hardware: weights were physical knobs
(potentiometers) turned by electric motors whenever the machine made a mistake.

The whole algorithm, in 3 lines:

    1. weighted_sum = w1*x1 + w2*x2 + ... + bias
    2. prediction   = 1 if weighted_sum >= 0 else 0        (the "step" function)
    3. if wrong:      w_i = w_i + learning_rate * (target - prediction) * x_i

See docs/HOW_IT_WORKS.md for the full explanation.
"""

import csv
import random


class Perceptron:
    def __init__(self, n_inputs, learning_rate=0.1, seed=None):
        rng = random.Random(seed)
        # Start with small random weights. The machine "knows nothing" yet.
        self.weights = [rng.uniform(-0.5, 0.5) for _ in range(n_inputs)]
        # The bias lets the decision line move away from the origin.
        # (Think of it as a weight attached to an input that is always 1.)
        self.bias = 0.0
        self.learning_rate = learning_rate

    # ------------------------------------------------------------------ #
    # Step 1: the artificial neuron adds up its weighted inputs.
    # ------------------------------------------------------------------ #
    def weighted_sum(self, x):
        total = self.bias
        for w, xi in zip(self.weights, x):
            total += w * xi
        return total

    # ------------------------------------------------------------------ #
    # Step 2: it "fires" (outputs 1) only if the sum reaches a threshold.
    # This all-or-nothing behaviour copies the McCulloch-Pitts neuron (1943).
    # ------------------------------------------------------------------ #
    def predict(self, x):
        return 1 if self.weighted_sum(x) >= 0 else 0

    # ------------------------------------------------------------------ #
    # Step 3: learning = nudging the weights after every mistake.
    # ------------------------------------------------------------------ #
    def train(self, X, y, epochs=50, on_step=None):
        """
        Show the examples to the perceptron again and again (each full pass
        is called an "epoch"). Returns a list: number of mistakes per epoch.

        on_step(epoch, x, target, prediction, perceptron) is an optional
        callback, called after every single example, so you can watch it learn.
        """
        mistakes_per_epoch = []

        for epoch in range(1, epochs + 1):
            mistakes = 0

            for x, target in zip(X, y):
                prediction = self.predict(x)
                error = target - prediction   # 0 if right, +1 or -1 if wrong

                if error != 0:
                    # Rosenblatt's learning rule:
                    #  - answered 0 but should be 1 -> add the input to the weights
                    #  - answered 1 but should be 0 -> subtract the input
                    for i in range(len(self.weights)):
                        self.weights[i] += self.learning_rate * error * x[i]
                    self.bias += self.learning_rate * error
                    mistakes += 1

                if on_step:
                    on_step(epoch, x, target, prediction, self)

            mistakes_per_epoch.append(mistakes)

            # A full pass with zero mistakes: nothing left to learn.
            if mistakes == 0:
                break

        return mistakes_per_epoch

    def accuracy(self, X, y):
        correct = sum(1 for x, t in zip(X, y) if self.predict(x) == t)
        return correct / len(y)


# ---------------------------------------------------------------------- #
# Small helpers shared by the example scripts.
# ---------------------------------------------------------------------- #
def load_csv(path):
    """Read a CSV file into a list of dicts (one dict per row)."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ascii_bar(n, scale=1, char="#"):
    return char * int(round(n * scale))
