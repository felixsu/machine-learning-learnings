"""Public mode: run the web app on a small shared server.

With `PUBLIC_MODE=1`, the heavy demos (Lesson 04 onwards, which train for
2–30 s and use up to ~1 GB of memory) only serve runs that were trained in
advance with `python -m app.warm`. Everything a visitor plays with after
loading a run (stepping, charts, drawing a digit, generating text) happens in
their browser, so the server only reads cached files. Lessons 01–03 and 07
train in well under a second and stay live. Practical examples P1 and P2
never touch the server.

The settings below are exactly what each demo page sends: its starting
settings, and the variants its main switch offers (the switch also changes
the epochs or learning rate, so those are listed too).
"""

from __future__ import annotations

import os

PUBLIC_MODE = os.environ.get("PUBLIC_MODE", "").strip().lower() in ("1", "true", "yes", "on")

# demo key -> [(label, request body as the page sends it)]
PRETRAINED: dict[str, list[tuple[str, dict]]] = {
    "digits": [
        ("1 hidden layer, 60,000 images", {"model": "mlp", "hidden": 100, "train_size": 60000, "lr": 0.5, "batch_size": 64, "epochs": 20, "seed": 1}),
        ("no hidden layer", {"model": "linear", "train_size": 60000, "lr": 0.5, "batch_size": 64, "epochs": 15, "seed": 1}),
        ("1 hidden layer, 500 images (overfitting)", {"model": "mlp", "hidden": 100, "train_size": 500, "lr": 0.5, "batch_size": 64, "epochs": 20, "seed": 1}),
    ],
    "cnn": [
        ("10,000 images, 8 epochs", {"train_size": 10000, "lr": 0.05, "batch_size": 64, "epochs": 8, "seed": 1}),
    ],
    "rnn": [
        ("CharLSTM", {"model": "lstm", "hidden": 64, "seq_len": 40, "batch_size": 32, "steps": 900, "lr": 0.008, "seed": 1}),
        ("SimpleRNN", {"model": "rnn", "hidden": 64, "seq_len": 40, "batch_size": 32, "steps": 900, "lr": 0.005, "seed": 1}),
    ],
    "embeddings": [
        ("Alice in Wonderland", {"corpus": "alice", "dim": 24, "window": 3, "negatives": 5, "epochs": 16, "lr": 0.05, "seed": 1}),
        ("Royal & everyday stories", {"corpus": "royal", "dim": 24, "window": 3, "negatives": 5, "epochs": 30, "lr": 0.05, "seed": 1}),
    ],
    "transformer": [
        ("learned positions", {"layers": 2, "heads": 4, "d_model": 64, "block_size": 64, "pos": "learned", "steps": 1000, "lr": 0.003, "seed": 1}),
        ("sine-wave positions", {"layers": 2, "heads": 4, "d_model": 64, "block_size": 64, "pos": "sinusoidal", "steps": 1000, "lr": 0.003, "seed": 1}),
    ],
}

LOCKED_MESSAGE = (
    "Training with new settings is turned off on the public site, which runs on a small shared server. "
    "This lesson shows the runs that were trained in advance: {labels}. "
    "To train with any settings, run the app on your own computer."
)


def locked_message(demo_key: str) -> str:
    labels = "; ".join(label for label, _ in PRETRAINED.get(demo_key, []))
    return LOCKED_MESSAGE.format(labels=labels or "none")


def site_info() -> dict:
    """What the frontend needs to know: is this the public site, and which runs are pre-trained."""
    return {
        "publicMode": PUBLIC_MODE,
        "pretrained": {key: [label for label, _ in runs] for key, runs in PRETRAINED.items()} if PUBLIC_MODE else {},
    }
