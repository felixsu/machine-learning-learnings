"""
A Multi-Layer Neural Network trained with Backpropagation (1986)
=================================================================

Lesson 01's perceptron could only draw ONE straight line, so it could never
learn XOR. The fix needs three ideas, all in this file:

  1. LAYERS        - put a "hidden" layer of neurons between input and output.
                     Each hidden neuron draws its own line, and the output
                     neuron combines them.
  2. SMOOTH OUTPUT - replace the hard 0/1 step with the S-shaped sigmoid, so a
                     neuron can say "0.73" instead of just "1". Now we can
                     measure HOW wrong it is, not just WHETHER it is wrong.
  3. BACKPROPAGATION - after each example, pass the blame for the error
                     backwards from the output to every hidden weight, then
                     nudge each weight downhill (gradient descent).

Plain Python only (no numpy), so every multiplication is visible.
See docs/HOW_IT_WORKS.md for the full explanation.
"""

import csv
import math
import random


# ---------------------------------------------------------------------- #
# The smooth activation function
# ---------------------------------------------------------------------- #
def sigmoid(z):
    """Squash any number into the range 0..1 with a smooth S-curve.

    big negative -> close to 0,   0 -> 0.5,   big positive -> close to 1
    """
    z = max(-60.0, min(60.0, z))   # avoid math overflow for huge numbers
    return 1.0 / (1.0 + math.exp(-z))


def sigmoid_slope(s):
    """How steep the sigmoid is at a point, given its output s = sigmoid(z).

    It's steepest (0.25) in the middle and almost flat (close to 0) at the
    ends. Backpropagation needs this to know how much a small change to the
    sum would change the output.
    """
    return s * (1.0 - s)


# ---------------------------------------------------------------------- #
# Stepping stone: ONE smooth neuron, no hidden layer
# ---------------------------------------------------------------------- #
class SigmoidNeuron:
    """A single neuron with a sigmoid, trained by gradient descent.

    It's the lesson 01 perceptron with a smooth output. It can still only
    draw one straight line, so it fails at XOR too. This shows that the smooth
    output alone isn't the fix. The hidden LAYER is.
    """

    def __init__(self, n_inputs, learning_rate=0.5, seed=None):
        rng = random.Random(seed)
        self.weights = [rng.uniform(-1, 1) for _ in range(n_inputs)]
        self.bias = rng.uniform(-1, 1)
        self.learning_rate = learning_rate

    def forward(self, x):
        return sigmoid(sum(w * xi for w, xi in zip(self.weights, x)) + self.bias)

    def predict(self, x):
        return 1 if self.forward(x) >= 0.5 else 0

    def train(self, X, y, epochs=1000, shuffle_seed=None):
        rng = random.Random(shuffle_seed)
        order = list(range(len(X)))
        history = []
        for _ in range(epochs):
            if shuffle_seed is not None:
                rng.shuffle(order)
            total_loss = 0.0
            for k in order:
                x, target = X[k], y[k]
                out = self.forward(x)
                total_loss += 0.5 * (out - target) ** 2
                delta = (out - target) * sigmoid_slope(out)
                for i in range(len(self.weights)):
                    self.weights[i] -= self.learning_rate * delta * x[i]
                self.bias -= self.learning_rate * delta
            history.append(total_loss / len(X))
        return history

    def accuracy(self, X, y):
        return sum(1 for x, t in zip(X, y) if self.predict(x) == t) / len(y)


# ---------------------------------------------------------------------- #
# The real thing: input -> hidden layer -> output, trained by backprop
# ---------------------------------------------------------------------- #
class NeuralNetwork:
    """
        inputs          hidden layer             output
        x1  ───┬───►  h1 = sigmoid(...)  ───┐
               ╳                           ├──►  out = sigmoid(...)
        x2  ───┴───►  h2 = sigmoid(...)  ───┘

    w_hidden[j][i] : weight from input i to hidden neuron j
    b_hidden[j]    : bias of hidden neuron j
    w_out[j]       : weight from hidden neuron j to the output
    b_out          : bias of the output neuron
    """

    def __init__(self, n_inputs, n_hidden, learning_rate=0.5, seed=None):
        rng = random.Random(seed)
        # Random starting weights. If they all started equal, every hidden
        # neuron would learn exactly the same thing ("symmetry").
        self.w_hidden = [[rng.uniform(-1, 1) for _ in range(n_inputs)]
                         for _ in range(n_hidden)]
        self.b_hidden = [rng.uniform(-1, 1) for _ in range(n_hidden)]
        self.w_out = [rng.uniform(-1, 1) for _ in range(n_hidden)]
        self.b_out = rng.uniform(-1, 1)
        self.learning_rate = learning_rate

    # ------------------------------------------------------------------ #
    # FORWARD PASS: compute the answer, layer by layer.
    # ------------------------------------------------------------------ #
    def forward(self, x):
        hidden = []
        for weights, bias in zip(self.w_hidden, self.b_hidden):
            z = sum(w * xi for w, xi in zip(weights, x)) + bias
            hidden.append(sigmoid(z))

        z_out = sum(w * h for w, h in zip(self.w_out, hidden)) + self.b_out
        out = sigmoid(z_out)
        return hidden, out

    def predict(self, x):
        _, out = self.forward(x)
        return 1 if out >= 0.5 else 0

    # ------------------------------------------------------------------ #
    # ONE LEARNING STEP: forward, measure error, backpropagate, update.
    # ------------------------------------------------------------------ #
    def train_step(self, x, target):
        lr = self.learning_rate

        # 1. Forward pass
        hidden, out = self.forward(x)

        # 2. How wrong are we? (squared error: always >= 0, and 0 = perfect)
        loss = 0.5 * (out - target) ** 2

        # 3. Blame at the OUTPUT neuron.
        #    (out - target) : how far off and in which direction
        #    sigmoid_slope  : how much the output reacts to its sum
        delta_out = (out - target) * sigmoid_slope(out)

        # 4. Pass the blame BACKWARDS to each hidden neuron.
        #    A hidden neuron gets blamed in proportion to how strongly it is
        #    connected to the output (w_out[j]). We use the weights BEFORE
        #    updating them.
        delta_hidden = [delta_out * self.w_out[j] * sigmoid_slope(hidden[j])
                        for j in range(len(hidden))]

        # 5. Gradient descent: move every weight a little "downhill".
        #    The pattern is always:  weight -= lr * (blame of the neuron it
        #    feeds into) * (signal coming in through that weight)
        for j in range(len(hidden)):
            self.w_out[j] -= lr * delta_out * hidden[j]
        self.b_out -= lr * delta_out

        for j in range(len(hidden)):
            for i in range(len(x)):
                self.w_hidden[j][i] -= lr * delta_hidden[j] * x[i]
            self.b_hidden[j] -= lr * delta_hidden[j]

        return {"hidden": hidden, "out": out, "loss": loss,
                "delta_out": delta_out, "delta_hidden": delta_hidden}

    def train(self, X, y, epochs=1000, shuffle_seed=None, on_epoch=None, on_step=None):
        """Returns the average loss of every epoch.

        shuffle_seed: if given, visit the examples in a new random order
        every epoch (usually helps on bigger datasets).
        on_epoch(epoch, average_loss): optional, called after every epoch.
        on_step(epoch, k, info, network): optional, called after every single
        weight update. k is the example's index in X, and info is the dict
        returned by train_step (hidden outputs, output, loss, deltas).
        """
        rng = random.Random(shuffle_seed)
        order = list(range(len(X)))
        history = []
        for epoch in range(1, epochs + 1):
            if shuffle_seed is not None:
                rng.shuffle(order)
            total = 0
            for k in order:
                info = self.train_step(X[k], y[k])
                total += info["loss"]
                if on_step:
                    on_step(epoch, k, info, self)
            history.append(total / len(X))
            if on_epoch:
                on_epoch(epoch, history[-1])
        return history

    def accuracy(self, X, y):
        return sum(1 for x, t in zip(X, y) if self.predict(x) == t) / len(y)


# ---------------------------------------------------------------------- #
# Helpers shared by the example scripts
# ---------------------------------------------------------------------- #
def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ascii_heatmap(output_fn, points, labels, x_range, y_range,
                  width=60, height=22, point_chars=("o", "X")):
    """Shade every spot on a grid by the model's output (0..1).

    ' ' = output near 0      '.' = leaning 0      ':' = leaning 1      '#' = near 1
    Real data points are drawn on top with point_chars.
    """
    shades = [(0.25, " "), (0.5, "."), (0.75, ":"), (1.01, "#")]
    (x0, x1), (y0, y1) = x_range, y_range
    grid = []
    for r in range(height):
        py = y1 - r / (height - 1) * (y1 - y0)
        row = []
        for c in range(width):
            px = x0 + c / (width - 1) * (x1 - x0)
            v = output_fn([px, py])
            row.append(next(ch for limit, ch in shades if v < limit))
        grid.append(row)
    for (px, py), lab in zip(points, labels):
        c = int(round((px - x0) / (x1 - x0) * (width - 1)))
        r = int(round((y1 - py) / (y1 - y0) * (height - 1)))
        if 0 <= r < height and 0 <= c < width:
            grid[r][c] = point_chars[lab]
    lines = [f"  {y1:5.1f} +" + "-" * width + "+"]
    lines += ["        |" + "".join(row) + "|" for row in grid]
    lines.append(f"  {y0:5.1f} +" + "-" * width + "+")
    lines.append(f"         {x0:<6.1f}{' ' * (width - 12)}{x1:>6.1f}")
    return "\n".join(lines)
