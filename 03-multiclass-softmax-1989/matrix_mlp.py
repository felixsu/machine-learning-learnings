"""
The Same Multi-Class Network Rewritten as NumPy Matrices (Rosetta Stone)
========================================================================

`softmax_mlp.py` wrote every sum and weight update with nested Python `for`
loops so you could see every multiplication. This file writes the **exact same
algorithm** using NumPy matrix multiplication (`@`) and transposes (`.T`):

  Plain Python loop (`softmax_mlp.py`)                NumPy matrix (`matrix_mlp.py`)
  --------------------------------------------------  -----------------------------------------------
  for each example b, hidden j: sum_i x[b,i]*w[i,j]   H = sigmoid(X @ w_hidden + b_hidden)
  for each example b, class c:  sum_j h[b,j]*w[j,c]   P = softmax(H @ w_out + b_out)
  (probs[c] - target[c]) / B                          delta_out = (P - one_hot(y)) / B
  sum_c delta_out[c] * w_out[j, c] * slope(h[j])      delta_hidden = (delta_out @ w_out.T) * slope(H)
  sum_b h[b, j] * delta_out[b, c]                     w_out    -= lr * (H.T @ delta_out)
  sum_b x[b, i] * delta_hidden[b, j]                  w_hidden -= lr * (X.T @ delta_hidden)

Run `compare_loops_and_matrices.py` to watch both versions execute on the same
4-flower mini-batch and confirm every number matches to 12+ decimal places.
And compare those 6 lines with Lesson 04's `network.py` — they are identical!
"""

import numpy as np


def sigmoid(z):
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_slope(s):
    return s * (1.0 - s)


def softmax(z):
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def one_hot(y, n_classes):
    y_arr = np.asarray(y, dtype=np.int64)
    targets = np.zeros((len(y_arr), n_classes), dtype=np.float64)
    targets[np.arange(len(y_arr)), y_arr] = 1.0
    return targets


def cross_entropy_loss(probs, y):
    y_arr = np.asarray(y, dtype=np.int64)
    true_probs = probs[np.arange(len(y_arr)), y_arr]
    return float(-np.mean(np.log(np.clip(true_probs, 1e-12, 1.0))))


class LinearMatrixSoftmax:
    """No hidden layer (`D` inputs -> `K` classes): one weight template per class."""

    def __init__(self, n_inputs, n_classes, learning_rate=0.5, seed=1):
        rng = np.random.default_rng(seed)
        self.n_inputs = n_inputs
        self.n_classes = n_classes
        self.w_out = rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs, n_classes))
        self.b_out = np.zeros(n_classes, dtype=np.float64)
        self.learning_rate = float(learning_rate)

    def forward_with_sums(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        z_out = X_arr @ self.w_out + self.b_out
        probs = softmax(z_out)
        return None, None, z_out, probs

    def forward(self, X):
        _, _, _, probs = self.forward_with_sums(X)
        return None, probs

    def predict(self, X):
        _, probs = self.forward(X)
        return np.argmax(probs, axis=-1)

    def loss(self, X, y):
        _, probs = self.forward(X)
        return cross_entropy_loss(probs, y)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def train_batch(self, X_batch, y_batch):
        X_arr = np.asarray(X_batch, dtype=np.float64)
        B = len(X_arr)
        _, probs = self.forward(X_arr)
        targets = one_hot(y_batch, self.n_classes)
        loss = cross_entropy_loss(probs, y_batch)
        delta_out = (probs - targets) / B
        self.w_out -= self.learning_rate * (X_arr.T @ delta_out)
        self.b_out -= self.learning_rate * np.sum(delta_out, axis=0)
        return {"loss": loss, "probs": probs, "delta_out": delta_out}

    def train(self, X, y, epochs=150, batch_size=16, shuffle_seed=1, on_epoch=None):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        n = len(X_arr)
        history = []
        for ep in range(1, epochs + 1):
            order = rng.permutation(n) if rng is not None else np.arange(n)
            total_loss = 0.0
            for start in range(0, n, batch_size):
                ids = order[start:start + batch_size]
                info = self.train_batch(X_arr[ids], y_arr[ids])
                total_loss += info["loss"] * len(ids)
            avg_loss = total_loss / n
            history.append(avg_loss)
            if on_epoch:
                on_epoch(ep, avg_loss, self)
        return history


class MatrixSoftmaxNetwork:
    """
    Shapes for a mini-batch of B examples, D inputs, H hidden neurons, K classes:
      X_batch      : (B, D)
      w_hidden     : (D, H)   <- column j holds hidden neuron j's D input weights
      b_hidden     : (H,)
      hidden       : (B, H)
      w_out        : (H, K)   <- column c holds class c's H hidden weights
      b_out        : (K,)
      probs        : (B, K)
    """

    def __init__(self, n_inputs, n_hidden, n_classes, learning_rate=0.2, seed=1):
        rng = np.random.default_rng(seed)
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.w_hidden = rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs, n_hidden))
        self.b_hidden = np.zeros(n_hidden, dtype=np.float64)
        self.w_out = rng.normal(0.0, 1.0 / np.sqrt(n_hidden), size=(n_hidden, n_classes))
        self.b_out = np.zeros(n_classes, dtype=np.float64)
        self.learning_rate = float(learning_rate)

    @classmethod
    def from_plain_network(cls, plain_net):
        """Copy exact weights from `softmax_mlp.SoftmaxNetwork` for 1-to-1 comparison.

        In `SoftmaxNetwork`, `w_hidden[j][i]` is `[n_hidden][n_inputs]` (one row
        per neuron). In matrix form, `X @ w_hidden` multiplies `(B, D) @ (D, H)`,
        so neuron `j` is **column** `j` — the transpose `.T`!
        """
        net = cls(
            plain_net.n_inputs,
            plain_net.n_hidden,
            plain_net.n_classes,
            learning_rate=plain_net.learning_rate,
            seed=0,
        )
        net.w_hidden = np.asarray(plain_net.w_hidden, dtype=np.float64).T.copy()
        net.b_hidden = np.asarray(plain_net.b_hidden, dtype=np.float64).copy()
        net.w_out = np.asarray(plain_net.w_out, dtype=np.float64).T.copy()
        net.b_out = np.asarray(plain_net.b_out, dtype=np.float64).copy()
        return net

    def forward_with_sums(self, X):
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

    def loss(self, X, y):
        _, probs = self.forward(X)
        return cross_entropy_loss(probs, y)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def train_batch(self, X_batch, y_batch):
        X_arr = np.asarray(X_batch, dtype=np.float64)
        lr = self.learning_rate
        B = len(X_arr)

        hidden, probs = self.forward(X_arr)
        targets = one_hot(y_batch, self.n_classes)
        loss = cross_entropy_loss(probs, y_batch)

        # (B, K): average output blame across the B examples in the mini-batch
        delta_out = (probs - targets) / B

        # (B, K) @ (K, H) -> (B, H): pass blame back through w_out.T!
        delta_hidden = (delta_out @ self.w_out.T) * sigmoid_slope(hidden)

        # (H, B) @ (B, K) -> (H, K) and (D, B) @ (B, H) -> (D, H): sum across batch!
        grad_w_out = hidden.T @ delta_out
        grad_b_out = np.sum(delta_out, axis=0)
        grad_w_hidden = X_arr.T @ delta_hidden
        grad_b_hidden = np.sum(delta_hidden, axis=0)

        self.w_out -= lr * grad_w_out
        self.b_out -= lr * grad_b_out
        self.w_hidden -= lr * grad_w_hidden
        self.b_hidden -= lr * grad_b_hidden

        return {
            "loss": loss,
            "hidden": hidden,
            "probs": probs,
            "delta_out": delta_out,
            "delta_hidden": delta_hidden,
            "grad_w_out": grad_w_out,
            "grad_w_hidden": grad_w_hidden,
        }

    def train(self, X, y, epochs=200, batch_size=16, shuffle_seed=1, on_epoch=None):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        n = len(X_arr)
        history = []
        for ep in range(1, epochs + 1):
            order = rng.permutation(n) if rng is not None else np.arange(n)
            total_loss = 0.0
            for start in range(0, n, batch_size):
                ids = order[start:start + batch_size]
                info = self.train_batch(X_arr[ids], y_arr[ids])
                total_loss += info["loss"] * len(ids)
            avg_loss = total_loss / n
            history.append(avg_loss)
            if on_epoch:
                on_epoch(ep, avg_loss, self)
        return history
