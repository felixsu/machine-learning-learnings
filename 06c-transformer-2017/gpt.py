"""
A Tiny GPT: the Transformer Decoder (2017-2018) in PyTorch
==========================================================

"Attention Is All You Need" (Vaswani et al., Google, 2017) built a translator
from stacked **self-attention** layers instead of recurrent loops. A year later
OpenAI's GPT kept only the half that writes text (the *decoder*) and trained it
to do one thing: predict the next token. Every large language model since,
including ChatGPT and Claude, is this same recipe made enormously bigger.

This file builds that recipe at toy size for *Alice in Wonderland*, one
character per token, so it can be compared directly with Lesson 06a's RNN and
LSTM on the same text:

    "Alice was beg"        71 characters -> token IDs
          |
    token embedding + position embedding      (Lesson 06b's lookup table, twice)
          |
    [ Block ] x n_layers:
        x = x + MultiHeadAttention(LayerNorm(x))   every char looks back at earlier chars
        x = x + MLP(LayerNorm(x))                  then thinks about what it gathered
          |
    LayerNorm -> Linear -> 71 logits per position -> softmax (Lesson 03)

**New in this lesson: PyTorch.** In Lessons 02-06b we wrote every gradient by
hand. Here we only write the *forward* pass. PyTorch records each operation as
it runs, and `loss.backward()` walks that record backwards applying the chain
rule: exactly Lesson 02's backpropagation, done automatically ("autograd").
`train_gpt.py --trace` checks its gradients against finite differences.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - friendly message for a missing install
    sys.exit(
        "This lesson needs PyTorch (CPU is fine):\n"
        "    pip install -r requirements.txt\n"
        "See README.md, 'Requirements'."
    )

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, "data", "alice_gpt.pt")


# ---------------------------------------------------------------------- #
# Part 1: one attention head
# ---------------------------------------------------------------------- #


class Head(nn.Module):
    """One causal self-attention head: the NumPy `single_head()` from attention_numpy.py.

        q = x W_q,  k = x W_k,  v = x W_v                  (T, d_head) each
        weights = softmax(q k^T / sqrt(d_head) + mask)      (T, T), rows sum to 1
        out     = weights v                                 (T, d_head)

    `nn.Linear(d_model, d_head, bias=False)` stores its matrix transposed, as
    (d_head, d_model), and computes x @ weight.T, so W_q = query.weight.T.
    """

    def __init__(self, d_model: int, d_head: int, block_size: int):
        super().__init__()
        self.d_head = d_head
        self.query = nn.Linear(d_model, d_head, bias=False)
        self.key = nn.Linear(d_model, d_head, bias=False)
        self.value = nn.Linear(d_model, d_head, bias=False)
        # True above the diagonal = "in the future": those scores become -inf.
        self.register_buffer("future", torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), diagonal=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[1]
        q, k, v = self.query(x), self.key(x), self.value(x)            # (B, T, d_head)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)       # (B, T, T)
        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))  # no peeking ahead
        weights = F.softmax(scores, dim=-1)
        return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Several heads side by side, each with its own small d_head = d_model / n_heads.

    One head might track "which quote am I inside?", another "what was the
    previous letter?". Their outputs are glued back together and mixed by one
    more linear layer (`proj`).
    """

    def __init__(self, d_model: int, n_heads: int, block_size: int):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        d_head = d_model // n_heads
        self.heads = nn.ModuleList(Head(d_model, d_head, block_size) for _ in range(n_heads))
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outs, weights = zip(*(h(x) for h in self.heads))
        return self.proj(torch.cat(outs, dim=-1)), torch.stack(weights, dim=1)  # weights: (B, H, T, T)


class Block(nn.Module):
    """One Transformer block: communicate (attention), then compute (MLP).

    Both halves are *residual*: x = x + f(LayerNorm(x)). The "+ x" is a straight
    highway for gradients, like the LSTM's cell conveyor belt in Lesson 06a, so
    blame reaches the first layer without fading. LayerNorm rescales each
    position's vector to mean 0 and spread 1 (then lets the model learn its own
    scale), keeping sums in the useful range, as Lesson 03's 1/sqrt(n) did.
    """

    def __init__(self, d_model: int, n_heads: int, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, block_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),  # a smooth ReLU (Lesson 05), standard in GPT models
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, weights = self.attn(self.ln1(x))
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, weights


# ---------------------------------------------------------------------- #
# Part 2: the whole model
# ---------------------------------------------------------------------- #


def sinusoidal_table(block_size: int, d_model: int) -> torch.Tensor:
    """The 2017 paper's fixed sin/cos positions (same formula as attention_numpy.sinusoidal_positions)."""
    pos = torch.arange(block_size, dtype=torch.float64)[:, None]
    i = torch.arange(0, d_model, 2, dtype=torch.float64)[None, :]
    angle = pos / torch.pow(torch.tensor(10000.0, dtype=torch.float64), i / d_model)
    pe = torch.zeros(block_size, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle[:, : d_model // 2])
    return pe.float()


class TinyGPT(nn.Module):
    """A character-level GPT. Default size: 2 layers, 4 heads, d_model 64 (about 113k weights)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        block_size: int = 64,
        pos: str = "learned",
        seed: int = 1,
    ):
        super().__init__()
        if pos not in ("learned", "sinusoidal"):
            raise ValueError("pos must be 'learned' or 'sinusoidal'")
        torch.manual_seed(seed)
        self.config = {
            "vocab_size": int(vocab_size),
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "n_heads": int(n_heads),
            "block_size": int(block_size),
            "pos": pos,
        }
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)  # Lesson 06b: a lookup table of vectors
        if pos == "learned":
            self.pos_emb = nn.Embedding(block_size, d_model)  # GPT: positions learned like words
        else:
            self.register_buffer("pos_table", sinusoidal_table(block_size, d_model))  # 2017: fixed waves
        self.blocks = nn.ModuleList(Block(d_model, n_heads, block_size) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        # GPT-2's choice: small random weights (std 0.02) and zero biases, so every
        # position starts near "all 71 characters equally likely" (loss ~ ln 71 = 4.26).
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def positions(self, T: int) -> torch.Tensor:
        if self.config["pos"] == "learned":
            return self.pos_emb(torch.arange(T, device=self.tok_emb.weight.device))
        return self.pos_table[:T]

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None, return_attention: bool = False
    ):
        """idx: (B, T) character IDs, T <= block_size.

        Returns (logits (B, T, V), loss or None) and, with return_attention=True,
        also a list with one (B, n_heads, T, T) attention tensor per layer.
        """
        T = idx.shape[1]
        if T > self.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.block_size}")
        x = self.tok_emb(idx) + self.positions(T)   # (B, T, d_model): what + where
        attentions = []
        for block in self.blocks:
            x, w = block(x)
            attentions.append(w)
        logits = self.lm_head(self.ln_f(x))           # (B, T, V)
        loss = None
        if targets is not None:
            # Lesson 03's cross-entropy, averaged over every position of every sequence.
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        if return_attention:
            return logits, loss, attentions
        return logits, loss

    @torch.no_grad()
    def generate(self, vocab, prompt: str = "Alice ", length: int = 200, temperature: float = 0.75, seed: int = 1) -> str:
        """Write `length` new characters after `prompt`, one at a time (like Lesson 06a's sample()).

        Each step feeds the last `block_size` characters back in, takes the
        logits at the final position, divides by the temperature, applies
        softmax and draws the next character.
        """
        was_training = self.training
        self.eval()
        rng = np.random.default_rng(seed)
        ids = [int(i) for i in vocab.encode(prompt)] or [0]
        t = max(0.05, float(temperature))
        for _ in range(length):
            context = torch.tensor([ids[-self.block_size :]], dtype=torch.long)
            logits, _ = self(context)
            z = logits[0, -1].double().numpy() / t
            p = np.exp(z - z.max())
            p /= p.sum()
            ids.append(int(rng.choice(len(p), p=p)))
        self.train(was_training)
        return vocab.decode(ids)

    # ------------------------------------------------------------------ #
    # Saving and loading
    # ------------------------------------------------------------------ #

    def save(self, path: str, vocab, extra: dict | None = None) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {"config": self.config, "chars": "".join(vocab.chars), "state_dict": self.state_dict(), **(extra or {})},
            path,
        )


def load_checkpoint(path: str = DEFAULT_CKPT):
    """Load a model saved by `TinyGPT.save()`. Returns (model, vocab, checkpoint dict)."""
    from alice_data import CharVocab

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyGPT(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, CharVocab(list(ckpt["chars"])), ckpt


# ---------------------------------------------------------------------- #
# Part 3: nothing is magic - PyTorch's head == the NumPy head
# ---------------------------------------------------------------------- #


def numpy_parity_check(T: int = 6, d_model: int = 8, d_head: int = 4, seed: int = 3) -> float:
    """Run one PyTorch `Head` and attention_numpy.single_head() on the same numbers.

    Returns the largest absolute difference between their outputs and attention
    weights (computed in float64, so it should be ~1e-16).
    """
    from attention_numpy import single_head

    torch.manual_seed(seed)
    head = Head(d_model, d_head, block_size=T).double()
    x = torch.randn(1, T, d_model, dtype=torch.float64)
    with torch.no_grad():
        out_t, w_t = head(x)
    ref = single_head(
        x[0].numpy(),
        head.query.weight.detach().numpy().T,
        head.key.weight.detach().numpy().T,
        head.value.weight.detach().numpy().T,
        causal=True,
    )
    return float(max(np.abs(out_t[0].numpy() - ref["out"]).max(), np.abs(w_t[0].numpy() - ref["weights"]).max()))
