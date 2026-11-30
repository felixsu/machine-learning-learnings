"""Training trace builder for Lesson 06c (Attention & the Transformer).

Runs the lesson's own code via `lesson_loader.load`: `train_gpt.train_model`
trains `gpt.TinyGPT` (PyTorch, CPU) exactly as `python3 train_gpt.py` does, and
`attention_numpy.build_worked_step` supplies the hand-checked "the white rabbit"
example from HOW_IT_WORKS.md section 3.

At each recorded step the weights are quantised to little-endian int16 tensors
(one float scale per tensor), so the browser can scrub through training, draw
every head's attention for any typed sentence, and sample text, all locally.
"""

from __future__ import annotations

import base64
import sys
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..lesson_loader import lesson_path, load

FOLDER = "06c-transformer-2017"
ALICE_FOLDER = "06a-recurrent-networks-1997"
MAX_TRANSFORMER_WORK = 4_200_000  # steps * batch_size * block_size; the lesson default is 2000 * 32 * 64
N_SNAPSHOTS = 9

PROBE_PROMPTS = [
    "'Off with her head!' the Queen shouted.",
    "'Oh dear! Oh dear! I shall be late!'",
    "Alice was beginning to get very tired",
]


class Params(BaseModel):
    layers: int = Field(default=2, ge=1, le=3)
    heads: Literal[1, 2, 4] = 4
    d_model: Literal[32, 48, 64] = 64
    block_size: int = Field(default=64, ge=16, le=64)
    pos: Literal["learned", "sinusoidal"] = "learned"
    batch_size: int = Field(default=32, ge=8, le=64)
    steps: int = Field(default=1000, ge=100, le=2000)
    lr: float = Field(default=3e-3, gt=0, le=0.02)
    seed: int = Field(default=1, ge=0, le=1_000_000)


def validate_params(p: Params) -> None:
    work = p.steps * p.batch_size * p.block_size
    if work > MAX_TRANSFORMER_WORK:
        raise ValueError(
            f"steps × batch_size × block_size = {work:,} exceeds limit ({MAX_TRANSFORMER_WORK:,}); "
            "lower steps, batch_size, or block_size."
        )
    if p.d_model % p.heads:
        raise ValueError(f"d_model {p.d_model} must be divisible by heads {p.heads}.")


def FINGERPRINT_FILES():
    return [
        lesson_path(FOLDER, "gpt.py"),
        lesson_path(FOLDER, "train_gpt.py"),
        lesson_path(FOLDER, "attention_numpy.py"),
        lesson_path(FOLDER, "alice_data.py"),
        lesson_path(ALICE_FOLDER, "data", "alice.txt"),
    ]


def _pack_weights(arr: np.ndarray) -> dict:
    arr64 = np.asarray(arr, dtype=np.float64)
    max_abs = float(np.max(np.abs(arr64))) if arr64.size else 0.0
    scale = max_abs / 32767.0 if max_abs > 0 else 1e-9
    quant = np.clip(np.round(arr64 / scale), -32767, 32767).astype("<i2")
    return {
        "shape": list(arr64.shape),
        "scale": round(scale, 12),
        "b64": base64.b64encode(quant.tobytes()).decode("ascii"),
    }


def export_weights(model) -> dict:
    """Every tensor the browser's forward pass needs, in plain (out, in) PyTorch layout.

    Each block's per-head query/key/value matrices are stacked into one
    (heads, d_head, d_model) array per kind.
    """
    def t(x):
        return x.detach().cpu().double().numpy()

    pos = model.pos_emb.weight if model.config["pos"] == "learned" else model.pos_table
    blocks = []
    for b in model.blocks:
        blocks.append({
            "ln1_w": t(b.ln1.weight), "ln1_b": t(b.ln1.bias),
            "q": np.stack([t(h.query.weight) for h in b.attn.heads]),
            "k": np.stack([t(h.key.weight) for h in b.attn.heads]),
            "v": np.stack([t(h.value.weight) for h in b.attn.heads]),
            "proj_w": t(b.attn.proj.weight), "proj_b": t(b.attn.proj.bias),
            "ln2_w": t(b.ln2.weight), "ln2_b": t(b.ln2.bias),
            "fc1_w": t(b.mlp[0].weight), "fc1_b": t(b.mlp[0].bias),
            "fc2_w": t(b.mlp[2].weight), "fc2_b": t(b.mlp[2].bias),
        })
    return {
        "tok_emb": t(model.tok_emb.weight),
        "pos_emb": t(pos),
        "blocks": blocks,
        "lnf_w": t(model.ln_f.weight), "lnf_b": t(model.ln_f.bias),
        "head_w": t(model.lm_head.weight), "head_b": t(model.lm_head.bias),
    }


def _pack_model(model) -> dict:
    w = export_weights(model)
    return {
        **{k: _pack_weights(v) for k, v in w.items() if k != "blocks"},
        "blocks": [{k: _pack_weights(v) for k, v in blk.items()} for blk in w["blocks"]],
    }


def _load_lesson_modules():
    """Load the lesson's own files; they import each other, so their folder must be importable."""
    folder_dir = str(lesson_path(FOLDER))
    added = folder_dir not in sys.path
    if added:
        sys.path.insert(0, folder_dir)
    try:
        attention = load(FOLDER, "attention_numpy.py")
        train_mod = load(FOLDER, "train_gpt.py")
        return attention, train_mod
    finally:
        if added and folder_dir in sys.path:
            sys.path.remove(folder_dir)


def trace(p: Params, progress_cb=None) -> dict:
    validate_params(p)
    attention, train_mod = _load_lesson_modules()
    torch = train_mod.torch
    torch.set_num_threads(2)  # leave CPU for the other job worker and the API

    text, vocab, train_ids, test_ids = train_mod.load_alice_splits()
    report_steps = sorted({0, *[int(round(p.steps * i / (N_SNAPSHOTS - 1))) for i in range(1, N_SNAPSHOTS)]})
    snapshots: list[dict] = []
    param_count = {}

    def on_record(model, snap: dict) -> None:
        param_count["n"] = model.parameter_count
        snapshots.append({
            **snap,
            "perplexity": round(float(np.exp(min(10.0, snap["testLoss"]))), 3),
            "weights": _pack_model(model),
        })
        if progress_cb:
            progress_cb(
                phase="training",
                epoch=snap["step"],
                totalEpochs=p.steps,
                progress=round(0.05 + 0.85 * snap["step"] / p.steps, 3),
                message=f"Step {snap['step']:,}/{p.steps:,} · test loss {snap['testLoss']:.3f} nats/char…",
            )

    if progress_cb:
        progress_cb(phase="training", epoch=0, totalEpochs=p.steps, progress=0.03,
                    message="Initialising the tiny GPT…")

    model, _ = train_mod.train_model(
        vocab, train_ids, test_ids,
        d_model=p.d_model, n_layers=p.layers, n_heads=p.heads, block_size=p.block_size, pos=p.pos,
        batch_size=p.batch_size, steps=p.steps, lr=p.lr, seed=p.seed,
        report_steps=report_steps, quiet=True, on_record=on_record,
    )

    if progress_cb:
        progress_cb(phase="evaluating", epoch=p.steps, totalEpochs=p.steps, progress=0.95,
                    message="Packing attention weights for the browser…")

    lstm = train_mod.LESSON_06A_RESULTS["lstm"]
    return {
        "kind": "transformer",
        "params": p.model_dump(),
        "config": model.config,
        "vocab": vocab.chars,
        "trainChars": int(len(train_ids)),
        "testChars": int(len(test_ids)),
        "parameterCount": int(param_count.get("n", model.parameter_count)),
        "randomLoss": round(float(np.log(vocab.size)), 4),
        "lstmReference": {"testLoss": lstm["test_loss"], "bpc": lstm["bpc"], "params": lstm["params"]},
        "probePrompts": PROBE_PROMPTS,
        "snapshots": snapshots,
        "workedStep": attention.build_worked_step(causal=True),
        "workedStepNoMask": attention.build_worked_step(causal=False),
    }
