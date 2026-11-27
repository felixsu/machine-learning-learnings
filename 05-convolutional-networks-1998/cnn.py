"""
Convolutional Neural Network from Scratch (1989-1998: LeNet-style TinyLeNet)
============================================================================

Lesson 04's plain MLP flattened each 28x28 digit into 784 independent numbers
and gave 100 hidden neurons 784 private weights each (79,510 weights total).
Because every weight was welded to one exact pixel coordinate, shifting a digit
by just 2 or 3 pixels broke the network.

This file builds a 2-layer LeNet-style Convolutional Neural Network in pure
NumPy, fixing that weakness with four ideas:

  1. CONVOLUTION (local 5x5 filters + weight sharing)
     Instead of 784 pixel-specific weights, each filter is a tiny 5x5 patch of
     25 weights that slides across EVERY position of the image. The same filter
     detects a vertical stroke whether it sits on the left, middle, or right.

  2. ReLU ACTIVATION + HE INITIALISATION
     `relu(z) = max(0, z)` has slope `1` for every positive activation (no flat
     sigmoid tail to stall deeper layers). Starting conv weights with standard
     deviation `sqrt(2 / fan_in)` compensates for ReLU zeroing half the values.

  3. MAX-POOLING (2x2, stride 2)
     Summarises each 2x2 patch by its strongest activation. That shrinks the
     feature map by half in both directions AND makes the network tolerant to
     small pixel shifts. During backprop, blame flows only to the winning pixel.

  4. HIERARCHICAL STACKING (edges -> strokes & curves -> digits)
     Input (1, 28, 28)
       -> Conv1 (6 filters of 1x5x5) + ReLU -> (6, 24, 24)    [   156 params]
       -> MaxPool (2x2)                     -> (6, 12, 12)    [     0 params]
       -> Conv2 (16 filters of 6x5x5) + ReLU-> (16, 8, 8)     [ 2,416 params]
       -> MaxPool (2x2)                     -> (16, 4, 4)     [     0 params]
       -> Flatten                           -> (256,)
       -> Fully connected (256 -> 10)       -> (10,) softmax  [ 2,570 params]
     Total: 5,142 parameters — 15.5x FEWER than Lesson 04's 79,510-weight MLP!

Implementation note (im2col):
  Sliding a 5x5 filter across 24x24 positions is mathematically identical to
  unfolding all 576 patches into rows of a matrix (`cols`) and multiplying
  `cols @ W_col + b` — the exact same matrix multiply from Lessons 03 and 04!
  Using `np.lib.stride_tricks.sliding_window_view` keeps the code short,
  readable, and fast enough to train on CPU without any deep-learning library.
"""

import numpy as np


# ---------------------------------------------------------------------- #
# Classic hand-designed 5x5 edge filters (Experiment 1 & web demo)
# ---------------------------------------------------------------------- #
HAND_FILTERS = [
    {
        "name": "Vertical edge",
        "short": "vertical",
        "description": "Fires along left-to-right vertical strokes (dark left, ink right).",
        "kernel": [
            [-1.0, -0.5, 0.0, 0.5, 1.0],
            [-1.0, -0.5, 0.0, 0.5, 1.0],
            [-1.0, -0.5, 0.0, 0.5, 1.0],
            [-1.0, -0.5, 0.0, 0.5, 1.0],
            [-1.0, -0.5, 0.0, 0.5, 1.0],
        ],
    },
    {
        "name": "Horizontal edge",
        "short": "horizontal",
        "description": "Fires along top-to-bottom horizontal bars (dark above, ink below).",
        "kernel": [
            [-1.0, -1.0, -1.0, -1.0, -1.0],
            [-0.5, -0.5, -0.5, -0.5, -0.5],
            [ 0.0,  0.0,  0.0,  0.0,  0.0],
            [ 0.5,  0.5,  0.5,  0.5,  0.5],
            [ 1.0,  1.0,  1.0,  1.0,  1.0],
        ],
    },
    {
        "name": "Diagonal /",
        "short": "diag_slash",
        "description": "Fires along strokes slanting up-right (/).",
        "kernel": [
            [-1.0, -0.5,  0.0,  0.5,  1.0],
            [-0.5,  0.0,  0.5,  1.0,  0.5],
            [ 0.0,  0.5,  1.0,  0.5,  0.0],
            [ 0.5,  1.0,  0.5,  0.0, -0.5],
            [ 1.0,  0.5,  0.0, -0.5, -1.0],
        ],
    },
    {
        "name": "Diagonal \\",
        "short": "diag_backslash",
        "description": "Fires along strokes slanting down-right (\\).",
        "kernel": [
            [ 1.0,  0.5,  0.0, -0.5, -1.0],
            [ 0.5,  1.0,  0.5,  0.0, -0.5],
            [ 0.0,  0.5,  1.0,  0.5,  0.0],
            [-0.5,  0.0,  0.5,  1.0,  0.5],
            [-1.0, -0.5,  0.0,  0.5,  1.0],
        ],
    },
]


# ---------------------------------------------------------------------- #
# Activations, loss and metrics
# ---------------------------------------------------------------------- #
def relu(z):
    """Rectified Linear Unit: keep positive activations, zero out negatives."""
    return np.maximum(0.0, z)


def relu_slope(z):
    """Derivative of ReLU: 1 where z > 0, else 0."""
    return (z > 0.0).astype(np.float64)


def softmax(z):
    """Convert raw output scores (logits) into probabilities that sum to 1."""
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def one_hot(y, n_classes=10):
    """Turn integer labels [5, 0, 4] into rows of 0s with a single 1."""
    y_arr = np.asarray(y, dtype=np.int64)
    targets = np.zeros((len(y_arr), n_classes), dtype=np.float64)
    targets[np.arange(len(y_arr)), y_arr] = 1.0
    return targets


def cross_entropy_loss(probs, y):
    """Average `-log(probability assigned to the true class)`."""
    y_arr = np.asarray(y, dtype=np.int64)
    true_probs = probs[np.arange(len(y_arr)), y_arr]
    return float(-np.mean(np.log(np.clip(true_probs, 1e-12, 1.0))))


def confusion_matrix(y_true, y_pred, n_classes=10):
    """10x10 table where row = true digit and column = predicted digit."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


# ---------------------------------------------------------------------- #
# 2D Convolution (valid, stride 1) via im2col matrix multiplication
# ---------------------------------------------------------------------- #
def conv2d_forward(X, W, b):
    """Slide C_out filters of shape (C_in, kH, kW) across X of shape (B, C_in, H, W_in).

    Returns:
      out   : shape (B, C_out, H - kH + 1, W_in - kW + 1)
      cache : values saved for `conv2d_backward`
    """
    B, C_in, H, W_in = X.shape
    C_out, w_c_in, kH, kW = W.shape
    if C_in != w_c_in:
        raise ValueError(f"Channel mismatch: X has {C_in}, W expects {w_c_in}")

    out_h = H - kH + 1
    out_w = W_in - kW + 1

    # Unfold every (C_in, kH, kW) patch into one row (im2col):
    # sliding_window_view produces shape (B, C_in, out_h, out_w, kH, kW)
    windows = np.lib.stride_tricks.sliding_window_view(X, (kH, kW), axis=(2, 3))
    cols = np.ascontiguousarray(windows.transpose(0, 2, 3, 1, 4, 5)).reshape(
        B * out_h * out_w, C_in * kH * kW
    )

    # Each filter becomes one column of W_col -> familiar `cols @ W_col + b`!
    W_col = W.reshape(C_out, -1).T  # (C_in * kH * kW, C_out)
    out_flat = cols @ W_col + b     # (B * out_h * out_w, C_out)
    out = out_flat.reshape(B, out_h, out_w, C_out).transpose(0, 3, 1, 2)

    cache = (X.shape, cols, W, out_h, out_w)
    return out, cache


def conv2d_backward(dout, cache, compute_dx=True):
    """Backpropagate upstream blame `dout` through a 2D convolution.

    Because every filter weight is SHARED across all (out_h * out_w) spatial
    positions, its gradient is the SUM of blame × input patch across all
    positions — which `cols.T @ dout_flat` computes in one matrix multiply.
    """
    X_shape, cols, W, out_h, out_w = cache
    B, C_in, H, W_in = X_shape
    C_out, _, kH, kW = W.shape

    dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, C_out)  # (B * out_h * out_w, C_out)

    # Filter weight & bias gradients (same `X.T @ delta` pattern as Lessons 03-04!)
    dW = (cols.T @ dout_flat).T.reshape(W.shape)
    db = np.sum(dout_flat, axis=0)

    if not compute_dx:
        return None, dW, db

    # Input gradient (col2im): scatter each patch's blame back to the pixels it touched
    W_col = W.reshape(C_out, -1).T
    dcols = (dout_flat @ W_col.T).reshape(B, out_h, out_w, C_in, kH, kW)
    dcols = dcols.transpose(0, 3, 1, 2, 4, 5)  # (B, C_in, out_h, out_w, kH, kW)

    dX = np.zeros(X_shape, dtype=np.float64)
    for kr in range(kH):
        for kc in range(kW):
            dX[:, :, kr:kr + out_h, kc:kc + out_w] += dcols[:, :, :, :, kr, kc]

    return dX, dW, db


# ---------------------------------------------------------------------- #
# 2x2 Max-Pooling (stride 2)
# ---------------------------------------------------------------------- #
def maxpool2d_forward(X):
    """Shrink every 2x2 block of X (B, C, H, W) to its maximum value.

    Records which of the 4 corners won (`argmax`), so backprop knows which
    pixel was responsible for the output.
    """
    B, C, H, W = X.shape
    if H % 2 != 0 or W % 2 != 0:
        raise ValueError(f"maxpool2d expects even spatial dimensions, got ({H}, {W})")
    oh, ow = H // 2, W // 2

    # Group each 2x2 cell along the final axis of length 4: [TL, TR, BL, BR]
    blocks = X.reshape(B, C, oh, 2, ow, 2).transpose(0, 1, 2, 4, 3, 5).reshape(B, C, oh, ow, 4)
    argmax = np.argmax(blocks, axis=-1)
    out = np.max(blocks, axis=-1)
    return out, (X.shape, argmax)


def maxpool2d_backward(dout, cache):
    """Route each 2x2 block's blame strictly to the pixel that won the max."""
    X_shape, argmax = cache
    B, C, H, W = X_shape
    oh, ow = H // 2, W // 2

    dblocks = np.zeros((B, C, oh, ow, 4), dtype=np.float64)
    np.put_along_axis(dblocks, argmax[..., None], dout[..., None], axis=-1)
    return dblocks.reshape(B, C, oh, ow, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(X_shape)


# ---------------------------------------------------------------------- #
# Helper: accept (B, 1, 28, 28), (B, 28, 28), (B, 784), or single images
# ---------------------------------------------------------------------- #
def as_image_batch(X):
    """Normalise input images into a float64 tensor of shape (B, 1, 28, 28)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 784:
        return arr.reshape(1, 1, 28, 28)
    if arr.ndim == 2 and arr.shape == (28, 28):
        return arr.reshape(1, 1, 28, 28)
    if arr.ndim == 2 and arr.shape[1] == 784:
        return arr.reshape(-1, 1, 28, 28)
    if arr.ndim == 3 and arr.shape[1:] == (28, 28):
        return arr[:, None, :, :]
    if arr.ndim == 4 and arr.shape[1:] == (1, 28, 28):
        return arr
    raise ValueError(f"Expected 28x28 grayscale image(s), got shape {arr.shape}")


# ---------------------------------------------------------------------- #
# Main model: 2-conv LeNet-style CNN (5,142 parameters)
# ---------------------------------------------------------------------- #
class TinyLeNet:
    """Compact 2-conv LeNet-style CNN for 28x28 MNIST digits.

    Layer shapes:
      Input   : (B,  1, 28, 28)
      Conv1   : (B,  6, 24, 24)  <- 6 filters of shape (1, 5, 5) + 6 biases   (  156 params)
      Pool1   : (B,  6, 12, 12)  <- 2x2 max-pool                              (    0 params)
      Conv2   : (B, 16,  8,  8)  <- 16 filters of shape (6, 5, 5) + 16 biases (2,416 params)
      Pool2   : (B, 16,  4,  4)  <- 2x2 max-pool                              (    0 params)
      Flatten : (B, 256)
      FC      : (B, 10)          <- 256x10 weights + 10 biases + softmax      (2,570 params)
    Total: 5,142 parameters.
    """

    def __init__(self, c1=6, c2=16, kernel_size=5, n_classes=10,
                 learning_rate=0.1, seed=1):
        rng = np.random.default_rng(seed)
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.kernel_size = int(kernel_size)
        self.n_classes = int(n_classes)
        self.learning_rate = float(learning_rate)

        k = self.kernel_size
        # Spatial sizes after two valid kxk convs and two 2x2 pools on 28x28 input
        h1 = 28 - k + 1       # 24
        p1 = h1 // 2          # 12
        h2 = p1 - k + 1       # 8
        p2 = h2 // 2          # 4
        self.flat_dim = self.c2 * p2 * p2  # 16 * 4 * 4 = 256

        # He (Kaiming) initialisation for ReLU layers: std = sqrt(2 / fan_in)
        fan_in_1 = 1 * k * k
        fan_in_2 = self.c1 * k * k
        self.conv1_w = rng.normal(0.0, np.sqrt(2.0 / fan_in_1), size=(self.c1, 1, k, k))
        self.conv1_b = np.zeros(self.c1, dtype=np.float64)

        self.conv2_w = rng.normal(0.0, np.sqrt(2.0 / fan_in_2), size=(self.c2, self.c1, k, k))
        self.conv2_b = np.zeros(self.c2, dtype=np.float64)

        # Xavier initialisation for the final linear layer into softmax
        self.fc_w = rng.normal(0.0, 1.0 / np.sqrt(self.flat_dim), size=(self.flat_dim, self.n_classes))
        self.fc_b = np.zeros(self.n_classes, dtype=np.float64)

    def parameter_count(self):
        """Total number of learnable weights and biases."""
        return int(
            self.conv1_w.size + self.conv1_b.size
            + self.conv2_w.size + self.conv2_b.size
            + self.fc_w.size + self.fc_b.size
        )

    def layer_parameter_counts(self):
        return {
            "conv1": int(self.conv1_w.size + self.conv1_b.size),
            "conv2": int(self.conv2_w.size + self.conv2_b.size),
            "fc": int(self.fc_w.size + self.fc_b.size),
            "total": self.parameter_count(),
        }

    # ------------------------------------------------------------------ #
    # FORWARD PASS
    # ------------------------------------------------------------------ #
    def forward_with_maps(self, X, keep_caches=False):
        """Run the full forward pass and return every intermediate feature map."""
        X4 = as_image_batch(X)

        z1, c1_cache = conv2d_forward(X4, self.conv1_w, self.conv1_b)
        a1 = relu(z1)
        p1, p1_cache = maxpool2d_forward(a1)

        z2, c2_cache = conv2d_forward(p1, self.conv2_w, self.conv2_b)
        a2 = relu(z2)
        p2, p2_cache = maxpool2d_forward(a2)

        flat = p2.reshape(len(X4), -1)
        z_out = flat @ self.fc_w + self.fc_b
        probs = softmax(z_out)

        result = {
            "z1": z1,
            "a1": a1,
            "p1": p1,
            "z2": z2,
            "a2": a2,
            "p2": p2,
            "flat": flat,
            "z_out": z_out,
            "probs": probs,
        }
        if keep_caches:
            result["caches"] = (c1_cache, p1_cache, c2_cache, p2_cache)
        return result

    def forward(self, X, eval_batch_size=512):
        """Return softmax probabilities of shape (N, 10), chunked for low RAM."""
        X4 = as_image_batch(X)
        n = len(X4)
        if n <= eval_batch_size:
            return self.forward_with_maps(X4)["probs"]
        chunks = [
            self.forward_with_maps(X4[i:i + eval_batch_size])["probs"]
            for i in range(0, n, eval_batch_size)
        ]
        return np.concatenate(chunks, axis=0)

    def predict(self, X, eval_batch_size=512):
        return np.argmax(self.forward(X, eval_batch_size=eval_batch_size), axis=-1)

    def accuracy(self, X, y, eval_batch_size=512):
        return float(np.mean(self.predict(X, eval_batch_size=eval_batch_size) == np.asarray(y)))

    def loss(self, X, y, eval_batch_size=512):
        return cross_entropy_loss(self.forward(X, eval_batch_size=eval_batch_size), y)

    # ------------------------------------------------------------------ #
    # BACKPROPAGATION & ONE MINI-BATCH LEARNING STEP
    # ------------------------------------------------------------------ #
    def gradients(self, X_batch, y_batch, compute_input_grad=False):
        """Compute loss, probabilities, and exact gradients for all 6 tensors."""
        X4 = as_image_batch(X_batch)
        batch_len = len(X4)

        fwd = self.forward_with_maps(X4, keep_caches=True)
        c1_cache, p1_cache, c2_cache, p2_cache = fwd["caches"]
        probs = fwd["probs"]

        targets = one_hot(y_batch, self.n_classes)
        loss = cross_entropy_loss(probs, y_batch)

        # 1. Output softmax + cross-entropy blame (exact same formula as Lessons 03-04!)
        delta_out = (probs - targets) / batch_len          # (B, 10)
        d_fc_w = fwd["flat"].T @ delta_out                 # (256, 10)
        d_fc_b = np.sum(delta_out, axis=0)                 # (10,)

        # 2. Unflatten blame back into Pool2 shape (B, 16, 4, 4)
        d_p2 = (delta_out @ self.fc_w.T).reshape(fwd["p2"].shape)

        # 3. Back through Pool2 -> ReLU2 -> Conv2
        d_a2 = maxpool2d_backward(d_p2, p2_cache)
        d_z2 = d_a2 * relu_slope(fwd["z2"])
        d_p1, d_conv2_w, d_conv2_b = conv2d_backward(d_z2, c2_cache, compute_dx=True)

        # 4. Back through Pool1 -> ReLU1 -> Conv1
        d_a1 = maxpool2d_backward(d_p1, p1_cache)
        d_z1 = d_a1 * relu_slope(fwd["z1"])
        d_x, d_conv1_w, d_conv1_b = conv2d_backward(d_z1, c1_cache, compute_dx=compute_input_grad)

        grads = {
            "conv1_w": d_conv1_w,
            "conv1_b": d_conv1_b,
            "conv2_w": d_conv2_w,
            "conv2_b": d_conv2_b,
            "fc_w": d_fc_w,
            "fc_b": d_fc_b,
        }
        if compute_input_grad:
            grads["x"] = d_x
        return loss, probs, grads, fwd

    def train_batch(self, X_batch, y_batch):
        """One mini-batch gradient descent update across all conv and FC weights."""
        loss, probs, grads, _ = self.gradients(X_batch, y_batch, compute_input_grad=False)
        lr = self.learning_rate

        self.conv1_w -= lr * grads["conv1_w"]
        self.conv1_b -= lr * grads["conv1_b"]
        self.conv2_w -= lr * grads["conv2_w"]
        self.conv2_b -= lr * grads["conv2_b"]
        self.fc_w -= lr * grads["fc_w"]
        self.fc_b -= lr * grads["fc_b"]

        return {"loss": loss, "probs": probs}

    def train(self, X, y, epochs=8, batch_size=64, shuffle_seed=1,
              on_epoch=None, on_batch=None):
        """Train over shuffled mini-batches and return the average loss per epoch."""
        X4 = as_image_batch(X)
        y_arr = np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        n = len(X4)
        n_batches = (n + batch_size - 1) // batch_size
        history = []

        for epoch in range(1, epochs + 1):
            order = rng.permutation(n) if rng is not None else np.arange(n)
            total_loss = 0.0
            for b_idx, start in enumerate(range(0, n, batch_size), start=1):
                batch_ids = order[start:start + batch_size]
                info = self.train_batch(X4[batch_ids], y_arr[batch_ids])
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
            conv1_w=self.conv1_w,
            conv1_b=self.conv1_b,
            conv2_w=self.conv2_w,
            conv2_b=self.conv2_b,
            fc_w=self.fc_w,
            fc_b=self.fc_b,
            learning_rate=np.array([self.learning_rate], dtype=np.float64),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            c1_w = data["conv1_w"].astype(np.float64)
            c2_w = data["conv2_w"].astype(np.float64)
            fc_w = data["fc_w"].astype(np.float64)
            net = cls(
                c1=c1_w.shape[0],
                c2=c2_w.shape[0],
                kernel_size=c1_w.shape[2],
                n_classes=fc_w.shape[1],
                learning_rate=float(data["learning_rate"][0]),
                seed=0,
            )
            net.conv1_w = c1_w
            net.conv1_b = data["conv1_b"].astype(np.float64)
            net.conv2_w = c2_w
            net.conv2_b = data["conv2_b"].astype(np.float64)
            net.fc_w = fc_w
            net.fc_b = data["fc_b"].astype(np.float64)
            return net


# ---------------------------------------------------------------------- #
# Numerical gradient check (verifies conv2d_backward + maxpool2d_backward)
# ---------------------------------------------------------------------- #
def check_gradients(seed=0, batch_size=3, samples_per_tensor=8, eps=1e-6):
    """Compare analytical backprop against central finite differences.

    Returns a dict mapping each parameter name to its maximum relative error.
    Errors < 1e-6 confirm that every conv, ReLU, max-pool, and FC derivative
    is implemented cleanly.
    """
    rng = np.random.default_rng(seed)
    net = TinyLeNet(seed=seed)
    # Small smooth random inputs avoid hitting exact ReLU kinks at 0
    X = rng.uniform(0.05, 0.95, size=(batch_size, 1, 28, 28))
    y = rng.integers(0, 10, size=(batch_size,))

    _, _, analytical, _ = net.gradients(X, y, compute_input_grad=False)
    errors = {}

    for name in ("conv1_w", "conv1_b", "conv2_w", "conv2_b", "fc_w", "fc_b"):
        tensor = getattr(net, name)
        grad = analytical[name]
        flat_t = tensor.ravel()
        flat_g = grad.ravel()

        idxs = rng.choice(len(flat_t), size=min(samples_per_tensor, len(flat_t)), replace=False)
        max_rel = 0.0
        for idx in idxs:
            orig = flat_t[idx]
            flat_t[idx] = orig + eps
            loss_plus = net.loss(X, y)
            flat_t[idx] = orig - eps
            loss_minus = net.loss(X, y)
            flat_t[idx] = orig

            num_g = (loss_plus - loss_minus) / (2.0 * eps)
            ana_g = flat_g[idx]
            denom = max(1.0, abs(num_g), abs(ana_g))
            rel = abs(num_g - ana_g) / denom
            if rel > max_rel:
                max_rel = float(rel)
        errors[name] = max_rel

    return errors
