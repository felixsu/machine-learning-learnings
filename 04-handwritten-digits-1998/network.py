"""
Handwritten Digit Recognition Network (1989-1998)
=================================================

This file is Lesson 03's `matrix_mlp.py` (which itself vectorised Lesson 02's
`mlp.py`) scaled up from 3 Iris species and tiny 3x5 grids to real 28x28
handwritten digit images (MNIST). The exact same four ingredients power it:

  1. MATRIX FORM (vectorisation)
     Instead of Python `for` loops over 784 inputs and 100 hidden neurons,
     one matrix multiply `X @ w_hidden + b_hidden` computes a whole batch of
     images at once in C speed via numpy.

  2. 10 OUTPUTS + SOFTMAX
     One output neuron per digit (0..9). Softmax turns their 10 raw scores
     into probabilities between 0 and 1 that add up to 1.0.

  3. CROSS-ENTROPY LOSS
     `loss = -log(probability given to the true digit)`. Paired with softmax,
     the output neuron's blame simplifies to `probability - target`, avoiding
     Lesson 02's flat-sigmoid slowdown when a neuron is confidently wrong.

  4. MINI-BATCHES + SCALED STARTING WEIGHTS
     Update weights after every 64 images instead of 1, and scale starting
     weights by `1 / sqrt(n_inputs)` so summing 784 inputs doesn't push every
     sigmoid straight into its flat ends on step 1.

The hidden layer still uses Lesson 02's sigmoid activation (ReLU arrives in
Lesson 05). See docs/HOW_IT_WORKS.md for the step-by-step explanation.
"""

import numpy as np


# ---------------------------------------------------------------------- #
# Activation functions and loss
# ---------------------------------------------------------------------- #
def sigmoid(z):
    """Squash any number (or numpy array) smoothly into the range 0..1."""
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_slope(s):
    """Slope of the sigmoid given its output s = sigmoid(z)."""
    return s * (1.0 - s)


def softmax(z):
    """Turn raw output scores (logits) into probabilities that add up to 1.

    Subtracting max(z) first leaves the probabilities unchanged mathematically
    (`e^(a-c) / sum e^(b-c) = e^a / sum e^b`), while preventing `np.exp` from
    overflowing on large numbers.
    """
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def one_hot(y, n_classes=10):
    """Turn digit labels like [5, 0, 4] into 10-element target rows.

    5 -> [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    """
    y_arr = np.asarray(y, dtype=np.int64)
    targets = np.zeros((len(y_arr), n_classes), dtype=np.float64)
    targets[np.arange(len(y_arr)), y_arr] = 1.0
    return targets


def cross_entropy_loss(probs, y):
    """Average `-log(probability assigned to the true class)`.

    prob = 0.99 -> loss 0.01  (confident and right)
    prob = 0.10 -> loss 2.30  (guessing randomly across 10 digits)
    prob = 0.01 -> loss 4.61  (confidently wrong -> huge penalty)
    """
    y_arr = np.asarray(y, dtype=np.int64)
    true_probs = probs[np.arange(len(y_arr)), y_arr]
    return float(-np.mean(np.log(np.clip(true_probs, 1e-12, 1.0))))


def confusion_matrix(y_true, y_pred, n_classes=10):
    """10x10 table where row = true digit and column = predicted digit."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


# ---------------------------------------------------------------------- #
# Stepping stone: NO hidden layer (784 pixels -> 10 digit scores)
# ---------------------------------------------------------------------- #
class LinearClassifier:
    """One layer of 10 neurons, one per digit, with softmax + cross-entropy.

    This is Lesson 01's linear idea adapted to 10 classes. Each output neuron
    has 784 weights — literally one template picture per digit. It already
    reaches ~92% on MNIST, which shows both how far linear matching goes and
    why hidden stroke-detector layers are needed for the remaining 8%.
    """

    def __init__(self, n_inputs=784, n_classes=10, learning_rate=0.5, seed=1):
        rng = np.random.default_rng(seed)
        self.n_inputs = n_inputs
        self.n_classes = n_classes
        self.W = rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs, n_classes))
        self.b = np.zeros(n_classes, dtype=np.float64)
        self.learning_rate = float(learning_rate)

    def forward(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return softmax(X_arr @ self.W + self.b)

    def predict(self, X):
        return np.argmax(self.forward(X), axis=-1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def loss(self, X, y):
        return cross_entropy_loss(self.forward(X), y)

    def train_batch(self, X_batch, y_batch):
        probs = self.forward(X_batch)
        loss = cross_entropy_loss(probs, y_batch)
        delta_out = (probs - one_hot(y_batch, self.n_classes)) / len(X_batch)
        self.W -= self.learning_rate * (X_batch.T @ delta_out)
        self.b -= self.learning_rate * np.sum(delta_out, axis=0)
        return {"loss": loss, "probs": probs, "delta_out": delta_out}

    def train(self, X, y, epochs=15, batch_size=64, shuffle_seed=1,
              on_epoch=None, on_batch=None):
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        n = len(X)
        n_batches = (n + batch_size - 1) // batch_size
        history = []

        for epoch in range(1, epochs + 1):
            order = rng.permutation(n) if rng is not None else np.arange(n)
            total_loss = 0.0
            for b_idx, start in enumerate(range(0, n, batch_size), start=1):
                batch_ids = order[start:start + batch_size]
                info = self.train_batch(X[batch_ids], y[batch_ids])
                total_loss += info["loss"] * len(batch_ids)
                if on_batch:
                    on_batch(epoch, b_idx, n_batches, info, self)
            avg_loss = total_loss / n
            history.append(avg_loss)
            if on_epoch:
                on_epoch(epoch, avg_loss, self)
        return history


# ---------------------------------------------------------------------- #
# Main model: 784 inputs -> hidden sigmoid layer -> 10 softmax outputs
# ---------------------------------------------------------------------- #
class DigitNetwork:
    """
        784 pixels           hidden layer              10 digit probabilities
        x[0..783]  ──►  h = sigmoid(X @ w_hidden + b)  ──►  p = softmax(h @ w_out + b)

    w_hidden : shape (784, n_hidden) — column j is hidden neuron j's 28x28 detector
    b_hidden : shape (n_hidden,)
    w_out    : shape (n_hidden, 10)  — how hidden neuron j votes for digits 0..9
    b_out    : shape (10,)
    """

    def __init__(self, n_inputs=784, n_hidden=100, n_classes=10,
                 learning_rate=0.5, seed=1):
        rng = np.random.default_rng(seed)
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        # Scale starting weights by 1/sqrt(fan_in) so initial weighted sums
        # have standard deviation ~1 and stay in the steep middle of sigmoid.
        self.w_hidden = rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs, n_hidden))
        self.b_hidden = np.zeros(n_hidden, dtype=np.float64)
        self.w_out = rng.normal(0.0, 1.0 / np.sqrt(n_hidden), size=(n_hidden, n_classes))
        self.b_out = np.zeros(n_classes, dtype=np.float64)
        self.learning_rate = float(learning_rate)

    # ------------------------------------------------------------------ #
    # FORWARD PASS
    # ------------------------------------------------------------------ #
    def forward_with_sums(self, X):
        """Return (z_hidden, hidden, z_out, probs) for one image or a batch."""
        X_arr = np.asarray(X, dtype=np.float64)
        z_hidden = X_arr @ self.w_hidden + self.b_hidden
        hidden = sigmoid(z_hidden)
        z_out = hidden @ self.w_out + self.b_out
        probs = softmax(z_out)
        return z_hidden, hidden, z_out, probs

    def forward(self, X):
        _, hidden, _, probs = self.forward_with_sums(X)
        return hidden, probs

    def predict(self, X):
        _, probs = self.forward(X)
        return np.argmax(probs, axis=-1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def loss(self, X, y):
        _, probs = self.forward(X)
        return cross_entropy_loss(probs, y)

    # ------------------------------------------------------------------ #
    # ONE MINI-BATCH LEARNING STEP
    # ------------------------------------------------------------------ #
    def train_batch(self, X_batch, y_batch):
        lr = self.learning_rate
        batch_len = len(X_batch)

        # 1. Forward pass for all images in the mini-batch at once
        hidden, probs = self.forward(X_batch)

        # 2. Measure error (average cross-entropy across the batch)
        targets = one_hot(y_batch, self.n_classes)
        loss = cross_entropy_loss(probs, y_batch)

        # 3. Blame at the 10 output neurons:
        #    For softmax + cross-entropy, the slope simplifies cleanly to
        #    (predicted probability - target). Dividing by batch_len averages
        #    the gradient over the mini-batch, so lr means the same thing
        #    whether batch_size is 1 or 64.
        delta_out = (probs - targets) / batch_len

        # 4. Pass blame backwards to the hidden neurons (matrix form of Lesson 02):
        #    each hidden neuron sums the blame from all 10 outputs weighted by
        #    how strongly it connects to them, scaled by its own sigmoid slope.
        delta_hidden = (delta_out @ self.w_out.T) * sigmoid_slope(hidden)

        # 5. Gradient descent: nudge every weight downhill
        self.w_out -= lr * (hidden.T @ delta_out)
        self.b_out -= lr * np.sum(delta_out, axis=0)
        self.w_hidden -= lr * (X_batch.T @ delta_hidden)
        self.b_hidden -= lr * np.sum(delta_hidden, axis=0)

        return {
            "loss": loss,
            "hidden": hidden,
            "probs": probs,
            "delta_out": delta_out,
            "delta_hidden": delta_hidden,
        }

    def train(self, X, y, epochs=20, batch_size=64, shuffle_seed=1,
              on_epoch=None, on_batch=None):
        """Train over mini-batches and return the average loss of each epoch."""
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        n = len(X)
        n_batches = (n + batch_size - 1) // batch_size
        history = []

        for epoch in range(1, epochs + 1):
            order = rng.permutation(n) if rng is not None else np.arange(n)
            total_loss = 0.0
            for b_idx, start in enumerate(range(0, n, batch_size), start=1):
                batch_ids = order[start:start + batch_size]
                info = self.train_batch(X[batch_ids], y[batch_ids])
                total_loss += info["loss"] * len(batch_ids)
                if on_batch:
                    on_batch(epoch, b_idx, n_batches, info, self)
            avg_loss = total_loss / n
            history.append(avg_loss)
            if on_epoch:
                on_epoch(epoch, avg_loss, self)
        return history

    # ------------------------------------------------------------------ #
    # Save / load learned weights (safe numpy arrays only, no pickle)
    # ------------------------------------------------------------------ #
    def save(self, path):
        np.savez_compressed(
            path,
            w_hidden=self.w_hidden,
            b_hidden=self.b_hidden,
            w_out=self.w_out,
            b_out=self.b_out,
            learning_rate=np.array([self.learning_rate], dtype=np.float64),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            w_hidden = data["w_hidden"]
            w_out = data["w_out"]
            net = cls(
                n_inputs=w_hidden.shape[0],
                n_hidden=w_hidden.shape[1],
                n_classes=w_out.shape[1],
                learning_rate=float(data["learning_rate"][0]),
                seed=0,
            )
            net.w_hidden = w_hidden.astype(np.float64)
            net.b_hidden = data["b_hidden"].astype(np.float64)
            net.w_out = w_out.astype(np.float64)
            net.b_out = data["b_out"].astype(np.float64)
            return net
