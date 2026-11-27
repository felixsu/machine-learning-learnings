"""Training trace builder for Lesson 03 (Handwritten digit recognition).

Imports and runs `03-handwritten-digits-1998/network.py` and `mnist_loader.py`
directly via `lesson_loader.load` so every loss, accuracy, confusion matrix and
worked-step number matches the CLI scripts and docs.

Weights at each epoch snapshot (0 .. epochs) are packed as little-endian int16
arrays with a per-tensor float scale so the browser can scrub smoothly across
all epochs, render 28x28 hidden stroke detectors, and run live digit-drawing
predictions at 60 fps while keeping the compressed trace small (~1.5 MB).
"""

import base64
from functools import lru_cache
from typing import Literal, Optional
import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..jobs import cache_root
from ..lesson_loader import lesson_path, load

FOLDER = "03-handwritten-digits-1998"
MAX_IMAGE_UPDATES = 1_800_000  # e.g. 30 epochs × 60,000 training images


class Params(BaseModel):
    model: Literal["mlp", "linear"] = "mlp"
    hidden: Optional[int] = Field(default=None, ge=8, le=256)
    lr: float = Field(default=0.5, gt=0, le=5.0)
    epochs: Optional[int] = Field(default=None, ge=1, le=40)
    batch_size: int = Field(default=64, ge=16, le=512)
    train_size: int = Field(default=60000, ge=100, le=60000)
    seed: int = Field(default=1, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def fill_defaults(self):
        is_linear = self.model == "linear"
        if self.hidden is None:
            self.hidden = 100
        if self.epochs is None:
            self.epochs = 15 if is_linear else 20
        return self


def FINGERPRINT_FILES():
    return [
        lesson_path(FOLDER, "network.py"),
        lesson_path(FOLDER, "mnist_loader.py"),
    ]


@lru_cache(maxsize=1)
def _cached_mnist_arrays(data_dir_str: str):
    loader = load(FOLDER, "mnist_loader.py")
    return loader.load_mnist(data_dir=data_dir_str, auto_download=False)


def _load_dataset(progress_cb=None):
    loader = load(FOLDER, "mnist_loader.py")
    repo_data = lesson_path(FOLDER, "data")
    if loader._has_mnist(str(repo_data)):
        return _cached_mnist_arrays(str(repo_data))

    # In Docker, /content is mounted read-only; if MNIST wasn't downloaded on
    # the host yet, fetch and verify it into the writable /cache volume.
    fallback_dir = cache_root() / "mnist"
    if not loader._has_mnist(str(fallback_dir)):
        downloader = load(FOLDER, "download_mnist.py")

        def on_file(idx, total, name):
            if progress_cb:
                progress_cb(
                    phase="downloading",
                    progress=round((idx - 1) / max(1, total) * 0.15, 3),
                    message=f"Downloading MNIST ({idx}/{total}): {name}…",
                )

        downloader.ensure_mnist(str(fallback_dir), quiet=True, on_file=on_file)
    return _cached_mnist_arrays(str(fallback_dir))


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


def _pack_pixels(pixels_float: np.ndarray) -> str:
    u8 = np.clip(np.round(pixels_float * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(u8.tobytes()).decode("ascii")


def _snapshot_linear(model):
    return {"W": _pack_weights(model.W), "b": _pack_weights(model.b)}


def _snapshot_mlp(net):
    return {
        "wHidden": _pack_weights(net.w_hidden),
        "bHidden": _pack_weights(net.b_hidden),
        "wOut": _pack_weights(net.w_out),
        "bOut": _pack_weights(net.b_out),
    }


def _worked_step(lesson, p: Params, X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Exact Python numbers for mini-batch #1's first image (like `--trace`)."""
    order = np.random.default_rng(p.seed).permutation(len(X_train))
    batch_ids = order[:p.batch_size]
    X_batch, y_batch = X_train[batch_ids], y_train[batch_ids]
    idx0 = int(batch_ids[0])
    x0, y0 = X_batch[0], int(y_batch[0])

    if p.model == "linear":
        m = lesson.LinearClassifier(784, 10, learning_rate=p.lr, seed=p.seed)
        z_all = X_batch @ m.W + m.b
        probs_all = lesson.softmax(z_all)
        z_out = z_all[0]
        probs = probs_all[0]
        batch_loss_before = lesson.cross_entropy_loss(probs_all, y_batch)
        m.train_batch(X_batch, y_batch)
        probs_after_all = m.forward(X_batch)
        probs_after = probs_after_all[0]
        batch_loss_after = lesson.cross_entropy_loss(probs_after_all, y_batch)
        hidden_sample = []
    else:
        m = lesson.DigitNetwork(784, p.hidden, 10, learning_rate=p.lr, seed=p.seed)
        _, h_before, z_all, probs_all = m.forward_with_sums(X_batch)
        z_out = z_all[0]
        probs = probs_all[0]
        batch_loss_before = lesson.cross_entropy_loss(probs_all, y_batch)
        hidden_sample = [round(float(v), 4) for v in h_before[0, :5]]
        m.train_batch(X_batch, y_batch)
        probs_after_all = m.forward(X_batch)[1]
        probs_after = probs_after_all[0]
        batch_loss_after = lesson.cross_entropy_loss(probs_after_all, y_batch)

    img_loss_before = float(-np.log(np.clip(probs[y0], 1e-12, 1.0)))
    img_loss_after = float(-np.log(np.clip(probs_after[y0], 1e-12, 1.0)))
    targets = lesson.one_hot([y0], 10)[0]
    return {
        "imageIndex": idx0,
        "batchSize": int(len(X_batch)),
        "target": int(y0),
        "lr": float(p.lr),
        "nonZeroPixels": int(np.sum(x0 > 0)),
        "pixelsB64": _pack_pixels(x0),
        "hiddenPreview": hidden_sample,
        "zOut": [round(float(v), 4) for v in z_out],
        "probsBefore": [round(float(v), 4) for v in probs],
        "blame": [round(float(probs[d] - targets[d]), 4) for d in range(10)],
        "lossBefore": round(img_loss_before, 4),
        "batchLossBefore": round(float(batch_loss_before), 4),
        "probsAfter": [round(float(v), 4) for v in probs_after],
        "lossAfter": round(img_loss_after, 4),
        "batchLossAfter": round(float(batch_loss_after), 4),
    }


def _select_gallery_samples(X_test: np.ndarray, y_test: np.ndarray, final_probs: np.ndarray) -> list[dict]:
    preds = np.argmax(final_probs, axis=1)
    conf = final_probs[np.arange(len(y_test)), preds]
    chosen_ids: list[int] = []
    seen: set[int] = set()

    def add(idx: int):
        if idx not in seen:
            seen.add(idx)
            chosen_ids.append(idx)

    # 3 clean examples of every digit 0..9
    for d in range(10):
        good = np.where((y_test == d) & (preds == d))[0]
        for idx in good[:3]:
            add(int(idx))

    # Up to 50 misclassified examples (sorted by confidence so the most
    # instructive confusions appear first, covering diverse digit pairs)
    wrong = np.where(preds != y_test)[0]
    wrong_sorted = wrong[np.argsort(-conf[wrong])]
    pair_counts: dict[tuple[int, int], int] = {}
    for idx in wrong_sorted:
        pair = (int(y_test[idx]), int(preds[idx]))
        if pair_counts.get(pair, 0) >= 3:
            continue
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        add(int(idx))
        if len(chosen_ids) >= 80:
            break

    return [
        {
            "testIndex": idx,
            "label": int(y_test[idx]),
            "pixelsB64": _pack_pixels(X_test[idx]),
        }
        for idx in chosen_ids
    ]


def trace(p: Params, progress_cb=None):
    total_work = p.epochs * p.train_size
    if total_work > MAX_IMAGE_UPDATES:
        raise ValueError(
            f"epochs × train_size = {total_work:,} exceeds the limit ({MAX_IMAGE_UPDATES:,}); "
            "lower epochs or training set size."
        )

    lesson = load(FOLDER, "network.py")
    (X_train_full, y_train_full), (X_test, y_test) = _load_dataset(progress_cb=progress_cb)
    X_train = X_train_full[:p.train_size]
    y_train = y_train_full[:p.train_size]

    is_linear = p.model == "linear"
    model = (
        lesson.LinearClassifier(784, 10, learning_rate=p.lr, seed=p.seed)
        if is_linear
        else lesson.DigitNetwork(784, p.hidden, 10, learning_rate=p.lr, seed=p.seed)
    )

    n_batches = (len(X_train) + p.batch_size - 1) // p.batch_size
    report_every = max(1, n_batches // 6)

    def evaluate_snapshot(epoch_num: int, running_train_loss: Optional[float]):
        if is_linear:
            tr_probs = model.forward(X_train)
            te_probs = model.forward(X_test)
            weights = _snapshot_linear(model)
        else:
            _, tr_probs = model.forward(X_train)
            _, te_probs = model.forward(X_test)
            weights = _snapshot_mlp(model)

        tr_preds = np.argmax(tr_probs, axis=1)
        te_preds = np.argmax(te_probs, axis=1)
        eval_tr_loss = lesson.cross_entropy_loss(tr_probs, y_train)
        te_loss = lesson.cross_entropy_loss(te_probs, y_test)
        tr_acc = float(np.mean(tr_preds == y_train))
        te_acc = float(np.mean(te_preds == y_test))
        cm = lesson.confusion_matrix(y_test, te_preds, 10)
        return {
            "epoch": epoch_num,
            "trainLoss": round(float(running_train_loss if running_train_loss is not None else eval_tr_loss), 6),
            "evalTrainLoss": round(float(eval_tr_loss), 6),
            "testLoss": round(float(te_loss), 6),
            "trainAccuracy": round(tr_acc, 6),
            "testAccuracy": round(te_acc, 6),
            "confusion": cm.tolist(),
            "weights": weights,
        }, te_probs

    if progress_cb:
        progress_cb(
            phase="training",
            epoch=0,
            totalEpochs=p.epochs,
            batch=0,
            totalBatches=n_batches,
            progress=0.02,
            message="Measuring random starting weights (epoch 0)…",
        )

    snap0, last_te_probs = evaluate_snapshot(0, None)
    snapshots = [snap0]

    def on_batch(epoch, b_idx, total_b, _info, _m):
        if progress_cb and (b_idx == 1 or b_idx % report_every == 0 or b_idx == total_b):
            frac = ((epoch - 1) + (b_idx / max(1, total_b))) / max(1, p.epochs)
            progress_cb(
                phase="training",
                epoch=epoch,
                totalEpochs=p.epochs,
                batch=b_idx,
                totalBatches=total_b,
                progress=round(0.03 + 0.94 * frac, 3),
                message=f"Epoch {epoch} / {p.epochs} · mini-batch {b_idx} / {total_b}",
            )

    def on_epoch(epoch, avg_loss, _m):
        nonlocal last_te_probs
        snap, last_te_probs = evaluate_snapshot(epoch, avg_loss)
        snapshots.append(snap)
        if progress_cb:
            frac = epoch / max(1, p.epochs)
            progress_cb(
                phase="training",
                epoch=epoch,
                totalEpochs=p.epochs,
                batch=n_batches,
                totalBatches=n_batches,
                progress=round(0.03 + 0.94 * frac, 3),
                message=(
                    f"Epoch {epoch} / {p.epochs} · loss {snap['trainLoss']:.4f} · "
                    f"test accuracy {snap['testAccuracy'] * 100:.2f}%"
                ),
            )

    model.train(
        X_train,
        y_train,
        epochs=p.epochs,
        batch_size=p.batch_size,
        shuffle_seed=p.seed,
        on_epoch=on_epoch,
        on_batch=on_batch,
    )

    if progress_cb:
        progress_cb(phase="evaluating", progress=0.98, message="Packing gallery and worked step…")

    n_params = (
        784 * 10 + 10
        if is_linear
        else 784 * p.hidden + p.hidden + p.hidden * 10 + 10
    )

    return {
        "kind": "digits",
        "params": p.model_dump(),
        "model": p.model,
        "hidden": 0 if is_linear else p.hidden,
        "trainSize": int(len(X_train)),
        "testSize": int(len(X_test)),
        "batchesPerEpoch": n_batches,
        "totalUpdates": p.epochs * n_batches,
        "parameterCount": n_params,
        "snapshots": snapshots,
        "samples": _select_gallery_samples(X_test, y_test, last_te_probs),
        "workedStep": _worked_step(lesson, p, X_train, y_train),
    }
