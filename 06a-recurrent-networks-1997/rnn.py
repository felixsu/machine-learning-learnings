"""
Recurrent Neural Networks from Scratch: Elman RNN (1990) & LSTM (1997)
======================================================================

Lessons 01-04 built feed-forward networks: an input `x` goes in, an answer `y`
comes out, and the network immediately forgets `x` ever happened. That works
for standalone flowers or single 28x28 digits, where row #17 has nothing to do
with row #16.

Language is different: order and memory are everything.
  * After `"Alic"`, the next character is almost certainly `'e'`.
  * After an opening quote `"` or bracket `[`, a closing `"` or `]` must
    eventually follow -- even 25 characters later!

This file builds the two historical architectures that gave neural networks a
working memory, using nothing but NumPy matrices:

  1. `SimpleRNN` (Jeffrey Elman, 1990)
     Adds a recurrent loop `h[t] = tanh(W_xh[x[t]] + h[t-1] @ W_hh + b_h)`.
     Trained by unrolling the loop across `T` steps and running Lesson 02/03's
     chain rule backwards through time (**Backpropagation Through Time**, BPTT).

  2. `CharLSTM` (Sepp Hochreiter & Juergen Schmidhuber, 1997; forget gate by
     Felix Gers, 2000)
     Solves the **vanishing gradient** problem (Hochreiter, 1991) by adding a
     separate **cell conveyor belt** `c[t] = f[t] * c[t-1] + i[t] * g[t]`
     guarded by learned 0..1 sigmoid switches (forget, input, output gates).
     Because `c[t]` updates by *addition* rather than repeated matrix
     multiplication through squashing slopes, gradients flow cleanly across
     dozens of time steps without shrinking to zero.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------- #
# Activations, softmax, cross-entropy, and gradient clipping
# ---------------------------------------------------------------------- #
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Squash numbers smoothly into (0, 1) -- used for LSTM 0..1 gates."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def softmax(z: np.ndarray) -> np.ndarray:
    """Turn raw character logits (..., V) into probabilities summing to 1."""
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def sequence_cross_entropy(probs: np.ndarray, targets: np.ndarray) -> float:
    """Average `-log p(true next char)` across batch and sequence `(B, T, V)`."""
    targets_arr = np.asarray(targets, dtype=np.int64)
    flat_probs = probs.reshape(-1, probs.shape[-1])
    flat_targets = targets_arr.reshape(-1)
    chosen = flat_probs[np.arange(len(flat_targets)), flat_targets]
    return float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))


def bits_per_char(nats_loss: float) -> float:
    """Convert natural-log cross-entropy (nats) into base-2 bits per character."""
    return float(nats_loss / np.log(2.0))


def clip_gradients(grads: list[np.ndarray], max_norm: float = 5.0) -> float:
    """Rescale all parameter gradients together if global norm exceeds `max_norm`.

    Recurrent loops multiply by `W_hh` at every step:
      * eigenvalues < 1 -> **vanishing gradients** (fixed by LSTM's cell belt)
      * eigenvalues > 1 -> **exploding gradients** (fixed by norm clipping!)
    """
    total_sq = sum(float(np.sum(g * g)) for g in grads)
    norm = float(np.sqrt(total_sq))
    if max_norm > 0 and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for g in grads:
            g *= scale
    return norm


# ---------------------------------------------------------------------- #
# Character vocabulary & mini-batch slicer
# ---------------------------------------------------------------------- #
class CharVocab:
    """Deterministic mapping between characters and integer IDs `0 .. V-1`."""

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.size = len(self.chars)
        self.char_to_ix = {ch: i for i, ch in enumerate(self.chars)}
        self.ix_to_char = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharVocab":
        return cls(sorted(set(text)))

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.char_to_ix[ch] for ch in text if ch in self.char_to_ix], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.ix_to_char[int(i)] for i in ids)

    def one_hot(self, ids) -> np.ndarray:
        arr = np.asarray(ids, dtype=np.int64)
        out = np.zeros((*arr.shape, self.size), dtype=np.float64)
        flat_out = out.reshape(-1, self.size)
        flat_ids = arr.reshape(-1)
        flat_out[np.arange(len(flat_ids)), flat_ids] = 1.0
        return out


def sample_subsequences(
    data_ids: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `batch_size` random `(input, next_char)` windows of length `seq_len`."""
    max_start = len(data_ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Text of length {len(data_ids)} is shorter than seq_len={seq_len} + 1.")
    starts = rng.integers(0, max_start + 1, size=batch_size)
    offsets = np.arange(seq_len)[None, :]
    X = data_ids[starts[:, None] + offsets]
    Y = data_ids[starts[:, None] + offsets + 1]
    return X, Y


# ---------------------------------------------------------------------- #
# Part 1: Jeffrey Elman's Simple Recurrent Network (1990)
# ---------------------------------------------------------------------- #
class SimpleRNN:
    """Character-level Elman RNN with `tanh` hidden state and softmax readout.

        x[t] (char ID) ──► W_xh[x[t]] ┐
                                      ├──► a[t] ──► h[t] = tanh(a[t]) ──► softmax(h[t] @ W_hy + b_y)
        h[t-1] (memory) ─► @ W_hh ────┘                     │
               ▲                                            │
               └────────── carried to step t+1 ─────────────┘
    """

    def __init__(
        self,
        vocab_size: int,
        n_hidden: int = 64,
        learning_rate: float = 0.01,
        seed: int = 1,
    ):
        rng = np.random.default_rng(seed)
        self.vocab_size = int(vocab_size)
        self.n_hidden = int(n_hidden)
        self.learning_rate = float(learning_rate)

        # 1/sqrt(fan_in) scaling (from Lesson 03) keeps initial sums inside
        # tanh's steep active zone (-1..+1). Recurrent weights W_hh use a
        # sub-unity spectral scale (0.65 / sqrt(H)) so repeated loops stay
        # stable instead of blowing up -- which also exposes why multiplying
        # by < 1 at every step causes gradients to vanish over long spans!
        self.W_xh = rng.normal(0.0, 1.0 / np.sqrt(vocab_size), size=(vocab_size, n_hidden))
        self.W_hh = rng.normal(0.0, 0.65 / np.sqrt(n_hidden), size=(n_hidden, n_hidden))
        self.b_h = np.zeros(n_hidden, dtype=np.float64)
        self.W_hy = rng.normal(0.0, 1.0 / np.sqrt(n_hidden), size=(n_hidden, vocab_size))
        self.b_y = np.zeros(vocab_size, dtype=np.float64)

        self._rms_cache = [np.zeros_like(p) for p in self.params()]

    def params(self) -> list[np.ndarray]:
        return [self.W_xh, self.W_hh, self.b_h, self.W_hy, self.b_y]

    @property
    def parameter_count(self) -> int:
        return sum(int(p.size) for p in self.params())

    def forward_batch(self, X_batch: np.ndarray, h0: np.ndarray | None = None) -> dict:
        """Unroll the RNN forward across `X_batch` of shape `(B, T)`."""
        X = np.asarray(X_batch, dtype=np.int64)
        B, T = X.shape
        H, V = self.n_hidden, self.vocab_size

        h_init = np.zeros((B, H), dtype=np.float64) if h0 is None else np.asarray(h0, dtype=np.float64).copy()
        a_all = np.zeros((B, T, H), dtype=np.float64)
        h_all = np.zeros((B, T, H), dtype=np.float64)
        z_all = np.zeros((B, T, V), dtype=np.float64)
        probs = np.zeros((B, T, V), dtype=np.float64)

        h_prev = h_init
        for t in range(T):
            # W_xh[X[:, t]] is identical to `one_hot(X[:, t]) @ W_xh`, just
            # skipping the V-1 multiplications by zero!
            a_t = self.W_xh[X[:, t]] + h_prev @ self.W_hh + self.b_h
            h_t = np.tanh(a_t)
            z_t = h_t @ self.W_hy + self.b_y
            p_t = softmax(z_t)

            a_all[:, t] = a_t
            h_all[:, t] = h_t
            z_all[:, t] = z_t
            probs[:, t] = p_t
            h_prev = h_t

        return {
            "X": X,
            "h0": h_init,
            "a": a_all,
            "h": h_all,
            "logits": z_all,
            "probs": probs,
            "h_last": h_prev,
        }

    def bptt_batch(
        self,
        X_batch: np.ndarray,
        Y_batch: np.ndarray,
        h0: np.ndarray | None = None,
        last_step_only: bool = False,
    ) -> tuple[float, list[np.ndarray], dict]:
        """Run forward + Backpropagation Through Time (BPTT).

        If `last_step_only=True`, only the prediction at `t = T - 1` incurs loss
        (used in `vanishing_gradient_demo.py` to test whether error at the end of
        a phrase can reach the opening delimiter at `t = 0`).
        """
        cache = self.forward_batch(X_batch, h0=h0)
        X = cache["X"]
        h_all = cache["h"]
        h_init = cache["h0"]
        probs = cache["probs"]
        Y = np.asarray(Y_batch, dtype=np.int64)
        B, T = X.shape

        if last_step_only:
            last_probs = probs[:, -1, :]
            y_last = Y[:, -1] if Y.ndim == 2 else Y
            chosen = last_probs[np.arange(B), y_last]
            loss = float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))
            delta_out = np.zeros_like(probs)
            delta_out[:, -1, :] = last_probs
            delta_out[np.arange(B), -1, y_last] -= 1.0
            delta_out /= B
        else:
            loss = sequence_cross_entropy(probs, Y)
            delta_out = probs.copy()
            b_idx = np.arange(B)[:, None]
            t_idx = np.arange(T)[None, :]
            delta_out[b_idx, t_idx, Y] -= 1.0
            delta_out /= (B * T)

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)
        dW_hy = np.zeros_like(self.W_hy)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros((B, self.n_hidden), dtype=np.float64)
        step_grad_norms = np.zeros(T, dtype=np.float64)

        for t in range(T - 1, -1, -1):
            do_t = delta_out[:, t, :]                     # (B, V): prob - target
            h_t = h_all[:, t, :]                          # (B, H)
            h_prev = h_init if t == 0 else h_all[:, t - 1, :]

            dW_hy += h_t.T @ do_t
            db_y += np.sum(do_t, axis=0)

            # Blame arriving at h[t]: immediate output error + future step t+1!
            dh = do_t @ self.W_hy.T + dh_next             # (B, H)
            step_grad_norms[t] = float(np.mean(np.linalg.norm(dh, axis=-1)) * (B if last_step_only else B * T))

            # Pass through tanh(a[t]): slope is (1 - h[t]^2) in [0, 1]
            da = dh * (1.0 - h_t * h_t)                   # (B, H)
            db_h += np.sum(da, axis=0)
            dW_hh += h_prev.T @ da
            np.add.at(dW_xh, X[:, t], da)

            # Carry blame one step further back in time!
            dh_next = da @ self.W_hh.T

        grads = [dW_xh, dW_hh, db_h, dW_hy, db_y]
        cache["delta_out"] = delta_out
        cache["step_grad_norms"] = step_grad_norms
        return loss, grads, cache

    def apply_gradients(
        self,
        grads: list[np.ndarray],
        optimizer: str = "rmsprop",
        clip_norm: float = 5.0,
        decay: float = 0.99,
    ) -> float:
        raw_norm = clip_gradients(grads, max_norm=clip_norm)
        lr = self.learning_rate
        if optimizer == "sgd":
            for param, grad in zip(self.params(), grads):
                param -= lr * grad
        elif optimizer == "rmsprop":
            for param, grad, sq in zip(self.params(), grads, self._rms_cache):
                sq *= decay
                sq += (1.0 - decay) * (grad * grad)
                param -= lr * grad / (np.sqrt(sq) + 1e-8)
        else:
            raise ValueError(f"Unknown optimizer {optimizer!r}")
        return raw_norm

    def train_batch(
        self,
        X_batch: np.ndarray,
        Y_batch: np.ndarray,
        optimizer: str = "rmsprop",
        clip_norm: float = 5.0,
        last_step_only: bool = False,
    ) -> dict:
        loss, grads, info = self.bptt_batch(X_batch, Y_batch, last_step_only=last_step_only)
        grad_norm = self.apply_gradients(grads, optimizer=optimizer, clip_norm=clip_norm)
        return {"loss": loss, "grad_norm": grad_norm, "step_grad_norms": info["step_grad_norms"]}

    def forward_trace(self, x_ids: np.ndarray) -> dict:
        """Detailed single-sequence trace for `--trace` and interactive gate scanner."""
        ids = np.asarray(x_ids, dtype=np.int64)
        out = self.forward_batch(ids[None, :])
        return {
            "h": out["h"][0],            # (T, H)
            "probs": out["probs"][0],    # (T, V)
            "logits": out["logits"][0],  # (T, V)
        }

    def sample(
        self,
        vocab: CharVocab,
        seed_text: str,
        length: int = 160,
        temperature: float = 0.8,
        seed: int = 1,
    ) -> str:
        rng = np.random.default_rng(seed)
        temp = max(0.05, float(temperature))
        prompt_ids = vocab.encode(seed_text)
        if len(prompt_ids) == 0:
            prompt_ids = np.array([0], dtype=np.int64)

        h = np.zeros((1, self.n_hidden), dtype=np.float64)
        # Warm up memory on all prompt characters except the last
        for idx in prompt_ids[:-1]:
            h = np.tanh(self.W_xh[[idx]] + h @ self.W_hh + self.b_h)

        curr_id = int(prompt_ids[-1])
        out_chars = [vocab.ix_to_char[int(i)] for i in prompt_ids]
        for _ in range(length):
            h = np.tanh(self.W_xh[[curr_id]] + h @ self.W_hh + self.b_h)
            logits = (h @ self.W_hy + self.b_y)[0] / temp
            probs = softmax(logits)
            curr_id = int(rng.choice(self.vocab_size, p=probs))
            out_chars.append(vocab.ix_to_char[curr_id])
        return "".join(out_chars)

    def save(self, path: str, vocab: CharVocab) -> None:
        np.savez_compressed(
            path,
            arch=np.array(["rnn"]),
            chars=np.array(["".join(vocab.chars)]),
            W_xh=self.W_xh,
            W_hh=self.W_hh,
            b_h=self.b_h,
            W_hy=self.W_hy,
            b_y=self.b_y,
            learning_rate=np.array([self.learning_rate], dtype=np.float64),
        )


# ---------------------------------------------------------------------- #
# Part 2: Hochreiter & Schmidhuber's Long Short-Term Memory (1997)
# ---------------------------------------------------------------------- #
class CharLSTM:
    """Character-level LSTM with forget, input, candidate, and output gates.

    All four gates read `x[t]` and `h[t-1]`, packed side-by-side into columns
    `[0:H] = f`, `[H:2H] = i`, `[2H:3H] = g`, `[3H:4H] = o` so one matrix
    multiply updates all four gates at once:

        f[t] = sigmoid(z_f)               <- Forget switch (0..1): keep c[t-1]?
        i[t] = sigmoid(z_i)               <- Input switch  (0..1): write g[t]?
        g[t] = tanh(z_g)                  <- Candidate fact (-1..+1)
        c[t] = f[t] * c[t-1] + i[t] * g[t]  <- CELL CONVEYOR BELT (addition!)
        o[t] = sigmoid(z_o)               <- Output switch (0..1): expose c[t]?
        h[t] = o[t] * tanh(c[t])
    """

    def __init__(
        self,
        vocab_size: int,
        n_hidden: int = 64,
        learning_rate: float = 0.008,
        seed: int = 1,
    ):
        rng = np.random.default_rng(seed)
        self.vocab_size = int(vocab_size)
        self.n_hidden = int(n_hidden)
        self.learning_rate = float(learning_rate)
        H = self.n_hidden

        self.W_x = rng.normal(0.0, 1.0 / np.sqrt(vocab_size), size=(vocab_size, 4 * H))
        self.W_h = rng.normal(0.0, 1.0 / np.sqrt(H), size=(H, 4 * H))
        self.b_gates = np.zeros(4 * H, dtype=np.float64)
        # Start the forget gate biased strongly open (+2.0 -> sigmoid(+2.0) = 0.88)
        # so the cell conveyor belt carries memories across 20+ steps right from
        # step 1 (Gers et al., 2000; Jozefowicz, Zaremba & Sutskever, 2015).
        self.b_gates[0:H] = 2.0

        self.W_hy = rng.normal(0.0, 1.0 / np.sqrt(H), size=(H, vocab_size))
        self.b_y = np.zeros(vocab_size, dtype=np.float64)

        self._rms_cache = [np.zeros_like(p) for p in self.params()]

    def params(self) -> list[np.ndarray]:
        return [self.W_x, self.W_h, self.b_gates, self.W_hy, self.b_y]

    @property
    def parameter_count(self) -> int:
        return sum(int(p.size) for p in self.params())

    def forward_batch(
        self,
        X_batch: np.ndarray,
        h0: np.ndarray | None = None,
        c0: np.ndarray | None = None,
    ) -> dict:
        """Unroll the 4-gate LSTM forward across `X_batch` of shape `(B, T)`."""
        X = np.asarray(X_batch, dtype=np.int64)
        B, T = X.shape
        H, V = self.n_hidden, self.vocab_size

        h_init = np.zeros((B, H), dtype=np.float64) if h0 is None else np.asarray(h0, dtype=np.float64).copy()
        c_init = np.zeros((B, H), dtype=np.float64) if c0 is None else np.asarray(c0, dtype=np.float64).copy()

        f_all = np.zeros((B, T, H), dtype=np.float64)
        i_all = np.zeros((B, T, H), dtype=np.float64)
        g_all = np.zeros((B, T, H), dtype=np.float64)
        o_all = np.zeros((B, T, H), dtype=np.float64)
        c_all = np.zeros((B, T, H), dtype=np.float64)
        tanh_c_all = np.zeros((B, T, H), dtype=np.float64)
        h_all = np.zeros((B, T, H), dtype=np.float64)
        z_all = np.zeros((B, T, V), dtype=np.float64)
        probs = np.zeros((B, T, V), dtype=np.float64)

        h_prev = h_init
        c_prev = c_init
        for t in range(T):
            gates_z = self.W_x[X[:, t]] + h_prev @ self.W_h + self.b_gates
            f_t = sigmoid(gates_z[:, 0 * H : 1 * H])
            i_t = sigmoid(gates_z[:, 1 * H : 2 * H])
            g_t = np.tanh(gates_z[:, 2 * H : 3 * H])
            o_t = sigmoid(gates_z[:, 3 * H : 4 * H])

            c_t = f_t * c_prev + i_t * g_t
            tc_t = np.tanh(c_t)
            h_t = o_t * tc_t

            logits_t = h_t @ self.W_hy + self.b_y
            probs_t = softmax(logits_t)

            f_all[:, t] = f_t
            i_all[:, t] = i_t
            g_all[:, t] = g_t
            o_all[:, t] = o_t
            c_all[:, t] = c_t
            tanh_c_all[:, t] = tc_t
            h_all[:, t] = h_t
            z_all[:, t] = logits_t
            probs[:, t] = probs_t

            h_prev = h_t
            c_prev = c_t

        return {
            "X": X,
            "h0": h_init,
            "c0": c_init,
            "f": f_all,
            "i": i_all,
            "g": g_all,
            "o": o_all,
            "c": c_all,
            "tanh_c": tanh_c_all,
            "h": h_all,
            "logits": z_all,
            "probs": probs,
            "h_last": h_prev,
            "c_last": c_prev,
        }

    def bptt_batch(
        self,
        X_batch: np.ndarray,
        Y_batch: np.ndarray,
        h0: np.ndarray | None = None,
        c0: np.ndarray | None = None,
        last_step_only: bool = False,
    ) -> tuple[float, list[np.ndarray], dict]:
        """Analytical Backpropagation Through Time across all 4 LSTM gates."""
        cache = self.forward_batch(X_batch, h0=h0, c0=c0)
        X = cache["X"]
        Y = np.asarray(Y_batch, dtype=np.int64)
        B, T = X.shape
        H = self.n_hidden
        probs = cache["probs"]

        if last_step_only:
            last_probs = probs[:, -1, :]
            y_last = Y[:, -1] if Y.ndim == 2 else Y
            chosen = last_probs[np.arange(B), y_last]
            loss = float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))
            delta_out = np.zeros_like(probs)
            delta_out[:, -1, :] = last_probs
            delta_out[np.arange(B), -1, y_last] -= 1.0
            delta_out /= B
        else:
            loss = sequence_cross_entropy(probs, Y)
            delta_out = probs.copy()
            b_idx = np.arange(B)[:, None]
            t_idx = np.arange(T)[None, :]
            delta_out[b_idx, t_idx, Y] -= 1.0
            delta_out /= (B * T)

        dW_x = np.zeros_like(self.W_x)
        dW_h = np.zeros_like(self.W_h)
        db_gates = np.zeros_like(self.b_gates)
        dW_hy = np.zeros_like(self.W_hy)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros((B, H), dtype=np.float64)
        dc_next = np.zeros((B, H), dtype=np.float64)
        step_grad_norms = np.zeros(T, dtype=np.float64)
        cell_grad_norms = np.zeros(T, dtype=np.float64)

        f_all, i_all, g_all, o_all = cache["f"], cache["i"], cache["g"], cache["o"]
        c_all, tanh_c_all, h_all = cache["c"], cache["tanh_c"], cache["h"]
        h_init, c_init = cache["h0"], cache["c0"]

        scale_factor = B if last_step_only else B * T

        for t in range(T - 1, -1, -1):
            do_y = delta_out[:, t, :]
            h_t = h_all[:, t, :]
            h_prev = h_init if t == 0 else h_all[:, t - 1, :]
            c_prev = c_init if t == 0 else c_all[:, t - 1, :]
            f_t, i_t, g_t, o_t, tc_t = f_all[:, t], i_all[:, t], g_all[:, t], o_all[:, t], tanh_c_all[:, t]

            dW_hy += h_t.T @ do_y
            db_y += np.sum(do_y, axis=0)

            dh = do_y @ self.W_hy.T + dh_next
            do = dh * tc_t
            dc = dh * o_t * (1.0 - tc_t * tc_t) + dc_next

            step_grad_norms[t] = float(np.mean(np.linalg.norm(dh, axis=-1)) * scale_factor)
            cell_grad_norms[t] = float(np.mean(np.linalg.norm(dc, axis=-1)) * scale_factor)

            df = dc * c_prev
            di = dc * g_t
            dg = dc * i_t
            dc_next = dc * f_t                        # <-- Highway: no W_h multiply!

            dz_f = df * f_t * (1.0 - f_t)
            dz_i = di * i_t * (1.0 - i_t)
            dz_g = dg * (1.0 - g_t * g_t)
            dz_o = do * o_t * (1.0 - o_t)

            dz = np.concatenate([dz_f, dz_i, dz_g, dz_o], axis=-1)
            dW_h += h_prev.T @ dz
            db_gates += np.sum(dz, axis=0)
            np.add.at(dW_x, X[:, t], dz)
            dh_next = dz @ self.W_h.T

        grads = [dW_x, dW_h, db_gates, dW_hy, db_y]
        cache["delta_out"] = delta_out
        cache["step_grad_norms"] = step_grad_norms
        cache["cell_grad_norms"] = cell_grad_norms
        return loss, grads, cache

    def apply_gradients(
        self,
        grads: list[np.ndarray],
        optimizer: str = "rmsprop",
        clip_norm: float = 5.0,
        decay: float = 0.99,
    ) -> float:
        raw_norm = clip_gradients(grads, max_norm=clip_norm)
        lr = self.learning_rate
        if optimizer == "sgd":
            for param, grad in zip(self.params(), grads):
                param -= lr * grad
        elif optimizer == "rmsprop":
            for param, grad, sq in zip(self.params(), grads, self._rms_cache):
                sq *= decay
                sq += (1.0 - decay) * (grad * grad)
                param -= lr * grad / (np.sqrt(sq) + 1e-8)
        else:
            raise ValueError(f"Unknown optimizer {optimizer!r}")
        return raw_norm

    def train_batch(
        self,
        X_batch: np.ndarray,
        Y_batch: np.ndarray,
        optimizer: str = "rmsprop",
        clip_norm: float = 5.0,
        last_step_only: bool = False,
    ) -> dict:
        loss, grads, info = self.bptt_batch(X_batch, Y_batch, last_step_only=last_step_only)
        grad_norm = self.apply_gradients(grads, optimizer=optimizer, clip_norm=clip_norm)
        return {
            "loss": loss,
            "grad_norm": grad_norm,
            "step_grad_norms": info["step_grad_norms"],
            "cell_grad_norms": info["cell_grad_norms"],
        }

    def forward_trace(self, x_ids: np.ndarray) -> dict:
        """Detailed single-sequence gate & state activations for inspection."""
        ids = np.asarray(x_ids, dtype=np.int64)
        out = self.forward_batch(ids[None, :])
        return {
            "f": out["f"][0],            # (T, H)
            "i": out["i"][0],            # (T, H)
            "g": out["g"][0],            # (T, H)
            "o": out["o"][0],            # (T, H)
            "c": out["c"][0],            # (T, H)
            "h": out["h"][0],            # (T, H)
            "probs": out["probs"][0],    # (T, V)
            "logits": out["logits"][0],  # (T, V)
        }

    def sample(
        self,
        vocab: CharVocab,
        seed_text: str,
        length: int = 160,
        temperature: float = 0.8,
        seed: int = 1,
    ) -> str:
        rng = np.random.default_rng(seed)
        temp = max(0.05, float(temperature))
        prompt_ids = vocab.encode(seed_text)
        if len(prompt_ids) == 0:
            prompt_ids = np.array([0], dtype=np.int64)

        H = self.n_hidden
        h = np.zeros((1, H), dtype=np.float64)
        c = np.zeros((1, H), dtype=np.float64)

        def step_one(ix: int, h_p: np.ndarray, c_p: np.ndarray):
            gz = self.W_x[[ix]] + h_p @ self.W_h + self.b_gates
            f_t = sigmoid(gz[:, 0 * H : 1 * H])
            i_t = sigmoid(gz[:, 1 * H : 2 * H])
            g_t = np.tanh(gz[:, 2 * H : 3 * H])
            o_t = sigmoid(gz[:, 3 * H : 4 * H])
            c_n = f_t * c_p + i_t * g_t
            h_n = o_t * np.tanh(c_n)
            return h_n, c_n

        for idx in prompt_ids[:-1]:
            h, c = step_one(int(idx), h, c)

        curr_id = int(prompt_ids[-1])
        out_chars = [vocab.ix_to_char[int(i)] for i in prompt_ids]
        for _ in range(length):
            h, c = step_one(curr_id, h, c)
            logits = (h @ self.W_hy + self.b_y)[0] / temp
            probs = softmax(logits)
            curr_id = int(rng.choice(self.vocab_size, p=probs))
            out_chars.append(vocab.ix_to_char[curr_id])
        return "".join(out_chars)

    def save(self, path: str, vocab: CharVocab) -> None:
        np.savez_compressed(
            path,
            arch=np.array(["lstm"]),
            chars=np.array(["".join(vocab.chars)]),
            W_x=self.W_x,
            W_h=self.W_h,
            b_gates=self.b_gates,
            W_hy=self.W_hy,
            b_y=self.b_y,
            learning_rate=np.array([self.learning_rate], dtype=np.float64),
        )


def load_checkpoint(path: str) -> tuple[SimpleRNN | CharLSTM, CharVocab]:
    """Safely load a `.npz` checkpoint (`allow_pickle=False`)."""
    with np.load(path, allow_pickle=False) as data:
        arch = str(data["arch"][0])
        chars = list(str(data["chars"][0]))
        vocab = CharVocab(chars)
        lr = float(data["learning_rate"][0])
        if arch == "rnn":
            W_xh = data["W_xh"].astype(np.float64)
            net = SimpleRNN(vocab.size, n_hidden=W_xh.shape[1], learning_rate=lr, seed=0)
            net.W_xh = W_xh
            net.W_hh = data["W_hh"].astype(np.float64)
            net.b_h = data["b_h"].astype(np.float64)
            net.W_hy = data["W_hy"].astype(np.float64)
            net.b_y = data["b_y"].astype(np.float64)
            return net, vocab
        if arch == "lstm":
            W_h = data["W_h"].astype(np.float64)
            net = CharLSTM(vocab.size, n_hidden=W_h.shape[0], learning_rate=lr, seed=0)
            net.W_x = data["W_x"].astype(np.float64)
            net.W_h = W_h
            net.b_gates = data["b_gates"].astype(np.float64)
            net.W_hy = data["W_hy"].astype(np.float64)
            net.b_y = data["b_y"].astype(np.float64)
            return net, vocab
        raise ValueError(f"Unknown checkpoint architecture {arch!r}")
