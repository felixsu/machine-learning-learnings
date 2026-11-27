"""
Multi-Class Neural Network with Softmax, Cross-Entropy & Mini-Batches (1989)
============================================================================

Lesson 02's `mlp.py` ended with ONE sigmoid output (`0` = no, `1` = yes),
trained one example at a time with squared error. Scaling up to real-world
recognition (like all 3 Iris species, or all 10 handwritten digits in Lesson 04)
needs four ideas — all written here in PLAIN PYTHON so every loop is visible:

  1. MULTIPLE OUTPUTS + SOFTMAX (Bridle, 1989)
     Give each class its own output neuron with a raw score `z[c]` ("logit").
     Softmax raises `e` to each score and divides by their sum, turning any
     list of scores into positive probabilities that add up to 1.0 (100%).

  2. CROSS-ENTROPY LOSS (`-log(p_true)`)
     With Lesson 02's sigmoid + squared error, a neuron that starts confidently
     wrong (`out = 0.001`, `target = 1`) sits on the flat tail of the S-curve,
     so its slope `out * (1 - out) = 0.001` chokes learning right when urgency
     is highest! Pairing softmax with `-log(p_true)` cancels the flat slope
     completely: the blame on output `c` is simply `probability[c] - target[c]`.

  3. MINI-BATCH AVERAGING
     Instead of updating weights after 1 noisy example (or waiting for all
     examples), average the blame over a small batch of `B` examples (e.g. 4 or
     16) before nudging each weight once.

  4. SCALED STARTING WEIGHTS (`1 / sqrt(n_inputs)`)
     Keep initial weighted sums near 0 even as the number of inputs grows, so
     hidden sigmoid neurons start in their steep middle zone instead of flat
     saturation.

See `matrix_mlp.py` for the exact same network rewritten as fast NumPy matrix
multiplications (`@`), and `docs/HOW_IT_WORKS.md` for the step-by-step guide.
"""

import csv
import math
import random


# ---------------------------------------------------------------------- #
# Activations, one-hot targets, and loss functions
# ---------------------------------------------------------------------- #
def sigmoid(z):
    """Smooth S-curve squashing any number into 0..1 (same as Lesson 02)."""
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def sigmoid_slope(s):
    """Slope of sigmoid given its output s = sigmoid(z). Max 0.25 at s = 0.5."""
    return s * (1.0 - s)


def softmax(logits):
    """Turn K raw scores (logits) into probabilities in 0..1 that sum to 1.0.

    Subtracting max(logits) before exp() leaves the probabilities unchanged
    mathematically (`e^(z - m) / sum e^(k - m) = e^z / sum e^k`) while making
    math.exp() overflow impossible even for huge scores.
    """
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def one_hot_row(target_class, n_classes):
    """Turn class index `c` into a K-element target list: 1 -> [0.0, 1.0, 0.0]."""
    row = [0.0] * n_classes
    row[int(target_class)] = 1.0
    return row


def cross_entropy_loss(probs, target_class):
    """`-log(probability given to the true class)`.

    prob = 0.99 -> 0.010  (confident and right)
    prob = 0.33 -> 1.099  (blind 1-in-3 guess)
    prob = 0.01 -> 4.605  (confidently wrong -> loud alarm!)
    """
    p_true = max(1e-12, min(1.0, probs[int(target_class)]))
    return -math.log(p_true)


def squared_error_loss(outputs, target_vec):
    """Lesson 02's squared error summed across K outputs: 0.5 * sum((out - t)^2)."""
    return 0.5 * sum((o - t) ** 2 for o, t in zip(outputs, target_vec))


def confusion_matrix(y_true, y_pred, n_classes):
    """K x K table where row = true class and column = predicted class."""
    cm = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        cm[int(t)][int(p)] += 1
    return cm


def _init_weight(rng, fan_in, init_mode):
    if init_mode == "scaled":
        return rng.gauss(0.0, 1.0 / math.sqrt(fan_in))
    if init_mode == "wide":
        return rng.uniform(-3.0, 3.0)
    raise ValueError(f"unknown init_mode {init_mode!r}; expected 'scaled' or 'wide'")


# ---------------------------------------------------------------------- #
# Stepping stone: NO hidden layer (inputs -> K class scores -> softmax)
# ---------------------------------------------------------------------- #
class LinearSoftmax:
    """One layer of K output neurons (no hidden layer), trained with softmax.

    Each class c has one weight per input plus a bias — so in 2D, pairs of
    classes meet along straight lines. Great when classes sit side-by-side
    (like Iris petals), helpless when one class surrounds another (`three_zones`).
    """

    def __init__(self, n_inputs, n_classes, learning_rate=0.1, seed=1,
                 loss_mode="cross_entropy", init_mode="scaled"):
        if loss_mode not in ("cross_entropy", "mse"):
            raise ValueError(f"unknown loss_mode {loss_mode!r}")
        rng = random.Random(seed)
        self.n_inputs = n_inputs
        self.n_classes = n_classes
        self.w_out = [[_init_weight(rng, n_inputs, init_mode) for _ in range(n_inputs)]
                      for _ in range(n_classes)]
        self.b_out = [0.0 if init_mode == "scaled" else rng.uniform(-1.0, 1.0)
                      for _ in range(n_classes)]
        self.learning_rate = float(learning_rate)
        self.loss_mode = loss_mode
        self.init_mode = init_mode

    def forward_with_sums(self, x):
        z_out = [sum(w * xi for w, xi in zip(weights, x)) + bias
                 for weights, bias in zip(self.w_out, self.b_out)]
        probs = softmax(z_out) if self.loss_mode == "cross_entropy" else [sigmoid(z) for z in z_out]
        return [], [], z_out, probs

    def forward(self, x):
        _, _, _, probs = self.forward_with_sums(x)
        return [], probs

    def predict(self, x):
        _, probs = self.forward(x)
        return max(range(self.n_classes), key=lambda c: probs[c])

    def example_loss(self, probs, target):
        if self.loss_mode == "cross_entropy":
            return cross_entropy_loss(probs, target)
        return squared_error_loss(probs, one_hot_row(target, self.n_classes))

    def loss(self, X, y):
        return sum(self.example_loss(self.forward(x)[1], t) for x, t in zip(X, y)) / len(X)

    def accuracy(self, X, y):
        return sum(1 for x, t in zip(X, y) if self.predict(x) == t) / len(y)

    def train_batch(self, X_batch, y_batch):
        lr = self.learning_rate
        B = len(X_batch)
        grad_w = [[0.0] * self.n_inputs for _ in range(self.n_classes)]
        grad_b = [0.0] * self.n_classes

        total_loss = 0.0
        z_out_list, probs_list, delta_out_list = [], [], []

        for x, target in zip(X_batch, y_batch):
            _, _, z_out, probs = self.forward_with_sums(x)
            target_vec = one_hot_row(target, self.n_classes)
            total_loss += self.example_loss(probs, target)
            if self.loss_mode == "cross_entropy":
                delta_out = [probs[c] - target_vec[c] for c in range(self.n_classes)]
            else:
                delta_out = [(probs[c] - target_vec[c]) * sigmoid_slope(probs[c])
                             for c in range(self.n_classes)]

            for c in range(self.n_classes):
                for i in range(self.n_inputs):
                    grad_w[c][i] += delta_out[c] * x[i]
                grad_b[c] += delta_out[c]

            z_out_list.append(z_out)
            probs_list.append(probs)
            delta_out_list.append(delta_out)

        for c in range(self.n_classes):
            for i in range(self.n_inputs):
                self.w_out[c][i] -= lr * (grad_w[c][i] / B)
            self.b_out[c] -= lr * (grad_b[c] / B)

        avg_delta_out = [grad_b[c] / B for c in range(self.n_classes)]
        return {
            "loss": total_loss / B,
            "hidden_list": [[] for _ in X_batch],
            "z_out_list": z_out_list,
            "probs_list": probs_list,
            "delta_out_list": delta_out_list,
            "avg_delta_out": avg_delta_out,
            "delta_hidden_list": [[] for _ in X_batch],
        }

    def train(self, X, y, epochs=200, batch_size=16, shuffle_seed=1,
              on_epoch=None, on_batch=None):
        rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
        n = len(X)
        n_batches = (n + batch_size - 1) // batch_size
        history = []
        for epoch in range(1, epochs + 1):
            order = list(range(n))
            if rng is not None:
                rng.shuffle(order)
            total_loss = 0.0
            for b_idx, start in enumerate(range(0, n, batch_size), start=1):
                batch_ids = order[start:start + batch_size]
                Xb = [X[k] for k in batch_ids]
                yb = [y[k] for k in batch_ids]
                info = self.train_batch(Xb, yb)
                total_loss += info["loss"] * len(batch_ids)
                if on_batch:
                    on_batch(epoch, b_idx, n_batches, batch_ids, info, self)
            avg_loss = total_loss / n
            history.append(avg_loss)
            if on_epoch:
                on_epoch(epoch, avg_loss, self)
        return history


# ---------------------------------------------------------------------- #
# Main model: inputs -> hidden sigmoid layer -> K softmax outputs
# ---------------------------------------------------------------------- #
class SoftmaxNetwork:
    """
        inputs            hidden layer               K class probabilities
        x[0..D-1]  ───►  h[j] = sigmoid(...)  ───►  p[c] = softmax(z_out)[c]

    w_hidden[j][i] : weight from input i to hidden neuron j
    b_hidden[j]    : bias of hidden neuron j
    w_out[c][j]    : weight from hidden neuron j to class c's score
    b_out[c]       : bias of class c's score

    loss_mode:
      * "cross_entropy" (default): softmax outputs + `-log(p_true)` loss, so
        output blame is cleanly `probs[c] - target[c]`.
      * "mse": Lesson 02's independent sigmoid outputs + squared error, where
        output blame `(out[c] - target[c]) * out[c] * (1 - out[c])` stalls
        whenever a neuron starts on a flat sigmoid tail.
    """

    def __init__(self, n_inputs, n_hidden, n_classes, learning_rate=0.1,
                 seed=1, loss_mode="cross_entropy", init_mode="scaled"):
        if loss_mode not in ("cross_entropy", "mse"):
            raise ValueError(f"unknown loss_mode {loss_mode!r}")
        rng = random.Random(seed)
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.learning_rate = float(learning_rate)
        self.loss_mode = loss_mode
        self.init_mode = init_mode

        self.w_hidden = [[_init_weight(rng, n_inputs, init_mode) for _ in range(n_inputs)]
                         for _ in range(n_hidden)]
        self.b_hidden = [0.0 if init_mode == "scaled" else rng.uniform(-1.0, 1.0)
                         for _ in range(n_hidden)]
        self.w_out = [[_init_weight(rng, n_hidden, init_mode) for _ in range(n_hidden)]
                      for _ in range(n_classes)]
        self.b_out = [0.0 if init_mode == "scaled" else rng.uniform(-1.0, 1.0)
                      for _ in range(n_classes)]

    # ------------------------------------------------------------------ #
    # FORWARD PASS
    # ------------------------------------------------------------------ #
    def forward_with_sums(self, x):
        z_hidden = [sum(w * xi for w, xi in zip(weights, x)) + bias
                    for weights, bias in zip(self.w_hidden, self.b_hidden)]
        hidden = [sigmoid(z) for z in z_hidden]

        z_out = [sum(w * h for w, h in zip(weights, hidden)) + bias
                 for weights, bias in zip(self.w_out, self.b_out)]
        if self.loss_mode == "cross_entropy":
            probs = softmax(z_out)
        else:
            probs = [sigmoid(z) for z in z_out]
        return z_hidden, hidden, z_out, probs

    def forward(self, x):
        _, hidden, _, probs = self.forward_with_sums(x)
        return hidden, probs

    def predict(self, x):
        _, probs = self.forward(x)
        return max(range(self.n_classes), key=lambda c: probs[c])

    def example_loss(self, probs, target):
        if self.loss_mode == "cross_entropy":
            return cross_entropy_loss(probs, target)
        return squared_error_loss(probs, one_hot_row(target, self.n_classes))

    def loss(self, X, y):
        return sum(self.example_loss(self.forward(x)[1], t) for x, t in zip(X, y)) / len(X)

    def accuracy(self, X, y):
        return sum(1 for x, t in zip(X, y) if self.predict(x) == t) / len(y)

    # ------------------------------------------------------------------ #
    # ONE MINI-BATCH LEARNING STEP (plain Python loops!)
    # ------------------------------------------------------------------ #
    def train_batch(self, X_batch, y_batch):
        lr = self.learning_rate
        B = len(X_batch)

        # Running sums of gradients across the B examples in this mini-batch
        grad_w_out = [[0.0] * self.n_hidden for _ in range(self.n_classes)]
        grad_b_out = [0.0] * self.n_classes
        grad_w_hidden = [[0.0] * self.n_inputs for _ in range(self.n_hidden)]
        grad_b_hidden = [0.0] * self.n_hidden

        total_loss = 0.0
        hidden_list, z_out_list, probs_list = [], [], []
        delta_out_list, delta_hidden_list = [], []

        for x, target in zip(X_batch, y_batch):
            # 1. Forward pass on one example
            _, hidden, z_out, probs = self.forward_with_sums(x)
            target_vec = one_hot_row(target, self.n_classes)

            # 2. Measure error
            total_loss += self.example_loss(probs, target)

            # 3. Blame at the K output neurons
            if self.loss_mode == "cross_entropy":
                # Softmax + cross-entropy magic: exp() and log() slopes cancel!
                delta_out = [probs[c] - target_vec[c] for c in range(self.n_classes)]
            else:
                # Lesson 02's squared error + sigmoid slope (can stall at 0 or 1)
                delta_out = [(probs[c] - target_vec[c]) * sigmoid_slope(probs[c])
                             for c in range(self.n_classes)]

            # 4. Pass blame backwards to each hidden neuron j:
            #    sum the blame from ALL K outputs weighted by w_out[c][j]!
            delta_hidden = []
            for j in range(self.n_hidden):
                blame_from_outputs = sum(delta_out[c] * self.w_out[c][j]
                                         for c in range(self.n_classes))
                delta_hidden.append(blame_from_outputs * sigmoid_slope(hidden[j]))

            # 5. Add this example's weight slopes into the batch totals
            for c in range(self.n_classes):
                for j in range(self.n_hidden):
                    grad_w_out[c][j] += delta_out[c] * hidden[j]
                grad_b_out[c] += delta_out[c]

            for j in range(self.n_hidden):
                for i in range(self.n_inputs):
                    grad_w_hidden[j][i] += delta_hidden[j] * x[i]
                grad_b_hidden[j] += delta_hidden[j]

            hidden_list.append(hidden)
            z_out_list.append(z_out)
            probs_list.append(probs)
            delta_out_list.append(delta_out)
            delta_hidden_list.append(delta_hidden)

        # 6. Divide by B (average across the mini-batch) and nudge weights once!
        for c in range(self.n_classes):
            for j in range(self.n_hidden):
                self.w_out[c][j] -= lr * (grad_w_out[c][j] / B)
            self.b_out[c] -= lr * (grad_b_out[c] / B)

        for j in range(self.n_hidden):
            for i in range(self.n_inputs):
                self.w_hidden[j][i] -= lr * (grad_w_hidden[j][i] / B)
            self.b_hidden[j] -= lr * (grad_b_hidden[j] / B)

        avg_delta_out = [grad_b_out[c] / B for c in range(self.n_classes)]
        return {
            "loss": total_loss / B,
            "hidden_list": hidden_list,
            "z_out_list": z_out_list,
            "probs_list": probs_list,
            "delta_out_list": delta_out_list,
            "avg_delta_out": avg_delta_out,
            "delta_hidden_list": delta_hidden_list,
        }

    def train(self, X, y, epochs=200, batch_size=16, shuffle_seed=1,
              on_epoch=None, on_batch=None):
        """Train over mini-batches and return the average loss of every epoch."""
        rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
        n = len(X)
        n_batches = (n + batch_size - 1) // batch_size
        history = []

        for epoch in range(1, epochs + 1):
            order = list(range(n))
            if rng is not None:
                rng.shuffle(order)
            total_loss = 0.0
            for b_idx, start in enumerate(range(0, n, batch_size), start=1):
                batch_ids = order[start:start + batch_size]
                Xb = [X[k] for k in batch_ids]
                yb = [y[k] for k in batch_ids]
                info = self.train_batch(Xb, yb)
                total_loss += info["loss"] * len(batch_ids)
                if on_batch:
                    on_batch(epoch, b_idx, n_batches, batch_ids, info, self)
            avg_loss = total_loss / n
            history.append(avg_loss)
            if on_epoch:
                on_epoch(epoch, avg_loss, self)
        return history


# ---------------------------------------------------------------------- #
# Shared CSV + terminal visualisation helpers
# ---------------------------------------------------------------------- #
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ascii_territory_map(predict_fn, points, labels, x_range, y_range,
                        width=62, height=20,
                        point_chars=("S", "V", "G"),
                        bg_chars=(".", ":", " ")):
    """Draw 3-class decision territories and data points in plain ASCII."""
    (x0, x1), (y0, y1) = x_range, y_range
    grid = []
    for r in range(height):
        py = y1 - r / (height - 1) * (y1 - y0)
        row = []
        for c in range(width):
            px = x0 + c / (width - 1) * (x1 - x0)
            cls = predict_fn([px, py])
            row.append(bg_chars[cls])
        grid.append(row)

    for (px, py), lab in zip(points, labels):
        c = int(round((px - x0) / (x1 - x0) * (width - 1)))
        r = int(round((y1 - py) / (y1 - y0) * (height - 1)))
        if 0 <= r < height and 0 <= c < width:
            grid[r][c] = point_chars[int(lab)]

    lines = [f"  {y1:5.1f} +" + "-" * width + "+"]
    lines += ["        |" + "".join(row) + "|" for row in grid]
    lines.append(f"  {y0:5.1f} +" + "-" * width + "+")
    lines.append(f"         {x0:<6.1f}{' ' * (width - 12)}{x1:>6.1f}")
    return "\n".join(lines)
