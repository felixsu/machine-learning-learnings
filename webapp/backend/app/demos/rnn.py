"""Training trace builder for Lesson 06a (Recurrent networks: Elman RNN & LSTM).

Imports and runs `06a-recurrent-networks-1997/rnn.py`, `train_char_rnn.py`, and
`vanishing_gradient_demo.py` directly via `lesson_loader.load` so every number,
loss, and worked-step trace matches the CLI scripts and docs.

Weights at each training snapshot are quantised to little-endian int16 tensors
with per-tensor float scales so the browser can scrub across training, run live
character-by-character gate scanning on any user-typed sentence, and sample
Wonderland continuations at any temperature at 60 fps.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from typing import Literal, Optional
import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..lesson_loader import lesson_path, load

FOLDER = "06a-recurrent-networks-1997"
MAX_RNN_WORK = 6_500_000  # e.g. 2000 steps * 32 batch * 64 seq_len = 4,096,000

PROBE_PROMPTS = [
    "'Oh dear! Oh dear!' said Alice (looking at her watch).",
    "Alice looked all round her at the flowers and the blades of grass,",
    "'Off with her head!' the Queen shouted at the top of her voice.",
]


class Params(BaseModel):
    model: Literal["lstm", "rnn"] = "lstm"
    hidden: int = Field(default=64, ge=16, le=96)
    seq_len: int = Field(default=40, ge=16, le=64)
    batch_size: int = Field(default=32, ge=8, le=64)
    steps: int = Field(default=900, ge=100, le=2000)
    lr: Optional[float] = Field(default=None, gt=0, le=0.5)
    seed: int = Field(default=1, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def fill_defaults(self):
        if self.lr is None:
            self.lr = 0.008 if self.model == "lstm" else 0.005
        return self


def validate_params(p: Params) -> None:
    total_work = p.steps * p.batch_size * p.seq_len
    if total_work > MAX_RNN_WORK:
        raise ValueError(
            f"steps × batch_size × seq_len = {total_work:,} exceeds limit ({MAX_RNN_WORK:,}); "
            "lower steps, batch_size, or seq_len."
        )


def FINGERPRINT_FILES():
    return [
        lesson_path(FOLDER, "rnn.py"),
        lesson_path(FOLDER, "train_char_rnn.py"),
        lesson_path(FOLDER, "vanishing_gradient_demo.py"),
        lesson_path(FOLDER, "data", "alice.txt"),
    ]


def _pack_weights(arr: np.ndarray) -> dict:
    arr64 = np.asarray(arr, dtype=np.float64)
    max_abs = float(np.max(np.abs(arr64)))
    scale = max_abs / 32767.0 if max_abs > 0 else 1e-9
    quant = np.clip(np.round(arr64 / scale), -32767, 32767).astype("<i2")
    return {
        "shape": list(arr64.shape),
        "scale": round(scale, 10),
        "b64": base64.b64encode(quant.tobytes()).decode("ascii"),
    }


def _pack_model(model, arch: str) -> dict:
    if arch == "lstm":
        return {
            "arch": "lstm",
            "W_x": _pack_weights(model.W_x),
            "W_h": _pack_weights(model.W_h),
            "b_gates": _pack_weights(model.b_gates),
            "W_hy": _pack_weights(model.W_hy),
            "b_y": _pack_weights(model.b_y),
        }
    return {
        "arch": "rnn",
        "W_xh": _pack_weights(model.W_xh),
        "W_hh": _pack_weights(model.W_hh),
        "b_h": _pack_weights(model.b_h),
        "W_hy": _pack_weights(model.W_hy),
        "b_y": _pack_weights(model.b_y),
    }


@lru_cache(maxsize=1)
def _cached_alice():
    alice_file = lesson_path(FOLDER, "data", "alice.txt")
    rnn_mod = load(FOLDER, "rnn.py")
    text = alice_file.read_text(encoding="utf-8")
    vocab = rnn_mod.CharVocab.from_text(text)
    ids = vocab.encode(text)
    split = int(len(ids) * 0.90)
    return text, vocab, ids[:split], ids[split:]


@lru_cache(maxsize=2)
def _cached_vanishing(seed: int) -> dict:
    import sys

    folder_dir = str(lesson_path(FOLDER))
    added = False
    if folder_dir not in sys.path:
        sys.path.insert(0, folder_dir)
        added = True
    try:
        vg = load(FOLDER, "vanishing_gradient_demo.py")
        return vg.run_vanishing_experiment(gaps=(4, 12, 22), steps=550, n_hidden=24, seed=seed)
    finally:
        if added and folder_dir in sys.path:
            sys.path.remove(folder_dir)


def _load_lesson_modules():
    import sys

    folder_dir = str(lesson_path(FOLDER))
    added = False
    if folder_dir not in sys.path:
        sys.path.insert(0, folder_dir)
        added = True
    try:
        rnn_mod = load(FOLDER, "rnn.py")
        train_mod = load(FOLDER, "train_char_rnn.py")
        return rnn_mod, train_mod
    finally:
        if added and folder_dir in sys.path:
            sys.path.remove(folder_dir)


def _fast_eval_loss(rnn_mod, model, eval_ids: np.ndarray, seq_len: int) -> float:
    n_seq = min(80, (len(eval_ids) - 1) // seq_len)
    starts = np.arange(n_seq) * seq_len
    X = np.stack([eval_ids[s : s + seq_len] for s in starts])
    Y = np.stack([eval_ids[s + 1 : s + seq_len + 1] for s in starts])
    probs = model.forward_batch(X)["probs"]
    return rnn_mod.sequence_cross_entropy(probs, Y)


def trace(p: Params, progress_cb=None) -> dict:
    validate_params(p)
    rnn_mod, train_mod = _load_lesson_modules()
    text, vocab, train_ids, test_ids = _cached_alice()

    is_lstm = p.model == "lstm"
    model = (
        rnn_mod.CharLSTM(vocab.size, n_hidden=p.hidden, learning_rate=p.lr, seed=p.seed)
        if is_lstm
        else rnn_mod.SimpleRNN(vocab.size, n_hidden=p.hidden, learning_rate=p.lr, seed=p.seed)
    )

    rng = np.random.default_rng(p.seed)
    # Aim for ~10 snapshots across the run so scrubbing shows crisp milestones
    snap_stride = max(25, p.steps // 8)
    snapshots = []

    def capture(step_num: int, running_loss: Optional[float]):
        te_loss = _fast_eval_loss(rnn_mod, model, test_ids, p.seq_len)
        tr_loss = (
            running_loss
            if running_loss is not None
            else _fast_eval_loss(rnn_mod, model, train_ids[:12000], p.seq_len)
        )
        sample = model.sample(vocab, seed_text="Alice ", length=180, temperature=0.75, seed=p.seed + step_num)
        snapshots.append({
            "step": step_num,
            "trainLoss": round(float(tr_loss), 4),
            "testLoss": round(float(te_loss), 4),
            "bpc": round(rnn_mod.bits_per_char(te_loss), 4),
            "perplexity": round(float(np.exp(min(10.0, te_loss))), 3),
            "sample": sample,
            "weights": _pack_model(model, p.model),
        })

    if progress_cb:
        progress_cb(
            phase="training",
            epoch=0,
            totalEpochs=p.steps,
            progress=0.04,
            message=f"Initialising {p.model.upper()} ({model.parameter_count:,} parameters)…",
        )

    capture(0, None)
    running = 0.0
    count = 0
    report_every = max(20, p.steps // 10)

    for step in range(1, p.steps + 1):
        Xb, Yb = rnn_mod.sample_subsequences(train_ids, batch_size=p.batch_size, seq_len=p.seq_len, rng=rng)
        info = model.train_batch(Xb, Yb, optimizer="rmsprop", clip_norm=5.0)
        running += info["loss"]
        count += 1

        if step == min(100, p.steps) or step % snap_stride == 0 or step == p.steps:
            avg_tr = running / max(1, count)
            capture(step, avg_tr)
            running = 0.0
            count = 0

        if progress_cb and (step % report_every == 0 or step == p.steps):
            progress_cb(
                phase="training",
                epoch=step,
                totalEpochs=p.steps,
                progress=round(0.05 + 0.85 * (step / p.steps), 3),
                message=f"Step {step:,}/{p.steps:,} · loss {info['loss']:.3f} nats/char…",
            )

    if is_lstm:
        rec_unit, _, _, _ = train_mod.find_quote_cell(model, vocab, text[:8000])
    else:
        probe_ids = vocab.encode(PROBE_PROMPTS[0])
        h_var = np.var(model.forward_trace(probe_ids)["h"], axis=0)
        rec_unit = int(np.argmax(h_var))

    if progress_cb:
        progress_cb(
            phase="evaluating",
            epoch=p.steps,
            totalEpochs=p.steps,
            progress=0.94,
            message="Computing vanishing-gradient horizon & worked BPTT trace…",
        )

    worked_step = train_mod.build_worked_step(vocab, word="Alice", n_hidden=16, lr=0.5, seed=p.seed)
    vanishing = _cached_vanishing(1)

    return {
        "kind": "rnn",
        "params": p.model_dump(),
        "vocab": vocab.chars,
        "trainChars": int(len(train_ids)),
        "testChars": int(len(test_ids)),
        "parameterCount": int(model.parameter_count),
        "randomLoss": round(float(np.log(vocab.size)), 4),
        "probePrompts": PROBE_PROMPTS,
        "recommendedUnit": int(rec_unit),
        "snapshots": snapshots,
        "workedStep": worked_step,
        "vanishing": vanishing,
    }
