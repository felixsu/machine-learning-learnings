"""Training trace builder for Lesson 05 (Convolutional Neural Networks).

Imports and runs `05-convolutional-networks-1998/cnn.py` directly via
`lesson_loader.load` (and reuses Lesson 04's MNIST dataset loader) so every
loss, accuracy, confusion matrix, shift curve, and worked-step number matches
the CLI scripts and docs.

Because TinyLeNet has only 5,142 parameters (15.5x fewer than Lesson 04's MLP),
packing every epoch's weights as little-endian int16 takes just ~10 KB per epoch,
allowing instant 60 fps epoch scrubbing, live feature-map inspection, interactive
5x5 receptive-field arithmetic, and real-time pixel shifting in the browser.
"""

from typing import Optional
import numpy as np
from pydantic import BaseModel, Field

from ..lesson_loader import lesson_path, load
from . import digits

FOLDER = "05-convolutional-networks-1998"
MAX_IMAGE_UPDATES = 600_000  # e.g. 10 epochs × 60,000 or 20 epochs × 30,000
SHIFTS = (-4, -3, -2, -1, 0, 1, 2, 3, 4)

# Verified Lesson 04 MLP (784 -> 100 -> 10, 79,510 weights, 60k train, 20 epochs, seed=1)
# accuracy on the 10,000 MNIST test digits shifted horizontally by dx pixels
# (matches `05-convolutional-networks-1998/shift_test.py` and `docs/HOW_IT_WORKS.md`).
MLP_PARAMETER_COUNT = 79_510
MLP_SHIFT_BASELINE = {
    -4: 0.3975,
    -3: 0.5792,
    -2: 0.8057,
    -1: 0.9534,
    0: 0.9787,
    1: 0.9599,
    2: 0.8244,
    3: 0.5774,
    4: 0.3554,
}


class Params(BaseModel):
    train_size: int = Field(default=10000, ge=500, le=60000)
    epochs: int = Field(default=8, ge=1, le=20)
    lr: float = Field(default=0.05, gt=0, le=1.0)
    batch_size: int = Field(default=64, ge=16, le=256)
    seed: int = Field(default=1, ge=0, le=1_000_000)


def FINGERPRINT_FILES():
    return [
        lesson_path(FOLDER, "cnn.py"),
        lesson_path(FOLDER, "mnist_data.py"),
        lesson_path("04-handwritten-digits-1998", "mnist_loader.py"),
    ]


def _snapshot_cnn(net):
    return {
        "conv1W": digits._pack_weights(net.conv1_w),
        "conv1B": digits._pack_weights(net.conv1_b),
        "conv2W": digits._pack_weights(net.conv2_w),
        "conv2B": digits._pack_weights(net.conv2_b),
        "fcW": digits._pack_weights(net.fc_w),
        "fcB": digits._pack_weights(net.fc_b),
    }


def _worked_step(lesson, p: Params, X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Exact Python numbers for mini-batch #1's first image (matches `train_cnn.py --trace`)."""
    net = lesson.TinyLeNet(learning_rate=p.lr, seed=p.seed)
    order = np.random.default_rng(p.seed).permutation(len(X_train))
    batch_ids = order[:p.batch_size]
    X_batch, y_batch = X_train[batch_ids], y_train[batch_ids]
    idx0 = int(batch_ids[0])
    x0 = X_batch[0, 0]
    y0 = int(y_batch[0])

    fwd = net.forward_with_maps(X_batch)
    z1_0 = fwd["z1"][0]
    a1_0 = fwd["a1"][0]
    p1_0 = fwd["p1"][0]
    a2_0 = fwd["a2"][0]
    z_out = fwd["z_out"][0]
    probs = fwd["probs"][0]

    f_idx = 0
    best_flat = int(np.argmax(z1_0[f_idx]))
    pr, pc = divmod(best_flat, 24)
    patch = x0[pr:pr + 5, pc:pc + 5]
    filt = net.conv1_w[f_idx, 0]
    bias = float(net.conv1_b[f_idx])
    dot_sum = float(np.sum(patch * filt))
    z_val = float(z1_0[f_idx, pr, pc])
    relu_val = float(a1_0[f_idx, pr, pc])

    pool_r, pool_c = pr // 2, pc // 2
    pool_block = a1_0[f_idx, pool_r * 2:pool_r * 2 + 2, pool_c * 2:pool_c * 2 + 2]
    pool_val = float(p1_0[f_idx, pool_r, pool_c])

    img_loss_before = float(-np.log(np.clip(probs[y0], 1e-12, 1.0)))
    batch_loss_before = lesson.cross_entropy_loss(fwd["probs"], y_batch)

    net.train_batch(X_batch, y_batch)
    probs_after_all = net.forward(X_batch)
    probs_after = probs_after_all[0]
    img_loss_after = float(-np.log(np.clip(probs_after[y0], 1e-12, 1.0)))
    batch_loss_after = lesson.cross_entropy_loss(probs_after_all, y_batch)

    targets = lesson.one_hot([y0], 10)[0]
    return {
        "imageIndex": idx0,
        "batchSize": int(len(X_batch)),
        "target": y0,
        "lr": float(p.lr),
        "nonZeroPixels": int(np.sum(x0 > 0)),
        "pixelsB64": digits._pack_pixels(x0.reshape(-1)),
        "filterIndex": f_idx,
        "patchRow": int(pr),
        "patchCol": int(pc),
        "patch": [round(float(v), 4) for v in patch.ravel()],
        "filter": [round(float(v), 4) for v in filt.ravel()],
        "bias": round(bias, 4),
        "dotSum": round(dot_sum, 4),
        "zVal": round(z_val, 4),
        "reluVal": round(relu_val, 4),
        "poolRow": int(pool_r),
        "poolCol": int(pool_c),
        "poolBlock": [round(float(v), 4) for v in pool_block.ravel()],
        "poolVal": round(pool_val, 4),
        "conv1ActivePct": round(float(np.mean(a1_0 > 0) * 100.0), 1),
        "conv2ActivePct": round(float(np.mean(a2_0 > 0) * 100.0), 1),
        "zOut": [round(float(v), 4) for v in z_out],
        "probsBefore": [round(float(v), 4) for v in probs],
        "blame": [round(float(probs[d] - targets[d]), 4) for d in range(10)],
        "lossBefore": round(img_loss_before, 4),
        "batchLossBefore": round(float(batch_loss_before), 4),
        "probsAfter": [round(float(v), 4) for v in probs_after],
        "lossAfter": round(img_loss_after, 4),
        "batchLossAfter": round(float(batch_loss_after), 4),
    }


def trace(p: Params, progress_cb=None):
    total_work = p.epochs * p.train_size
    if total_work > MAX_IMAGE_UPDATES:
        raise ValueError(
            f"epochs × train_size = {total_work:,} exceeds the limit ({MAX_IMAGE_UPDATES:,}); "
            "lower epochs or training set size."
        )

    lesson = load(FOLDER, "cnn.py")
    data_helpers = load(FOLDER, "mnist_data.py")

    (X_train_flat, y_train_full), (X_test_flat, y_test) = digits._load_dataset(progress_cb=progress_cb)
    X_train = X_train_flat[:p.train_size].reshape(-1, 1, 28, 28)
    y_train = y_train_full[:p.train_size]
    X_test = X_test_flat.reshape(-1, 1, 28, 28)

    net = lesson.TinyLeNet(learning_rate=p.lr, seed=p.seed)
    n_batches = (len(X_train) + p.batch_size - 1) // p.batch_size
    report_every = max(1, n_batches // 6)

    def evaluate_snapshot(epoch_num: int, running_train_loss: Optional[float]):
        tr_probs = net.forward(X_train)
        te_probs = net.forward(X_test)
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
            "weights": _snapshot_cnn(net),
        }, te_probs

    if progress_cb:
        progress_cb(
            phase="training",
            epoch=0,
            totalEpochs=p.epochs,
            batch=0,
            totalBatches=n_batches,
            progress=0.02,
            message="Measuring random starting filters (epoch 0)…",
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
                progress=round(0.03 + 0.85 * frac, 3),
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
                progress=round(0.03 + 0.85 * frac, 3),
                message=(
                    f"Epoch {epoch} / {p.epochs} · loss {snap['trainLoss']:.4f} · "
                    f"test accuracy {snap['testAccuracy'] * 100:.2f}%"
                ),
            )

    net.train(
        X_train,
        y_train,
        epochs=p.epochs,
        batch_size=p.batch_size,
        shuffle_seed=p.seed,
        on_epoch=on_epoch,
        on_batch=on_batch,
    )

    if progress_cb:
        progress_cb(phase="evaluating", progress=0.90, message="Running horizontal shift test (−4..+4 px)…")

    shift_curve = []
    for i, dx in enumerate(SHIFTS):
        if dx == 0:
            cnn_acc = float(snapshots[-1]["testAccuracy"])
        else:
            X_sh = data_helpers.shift_images(X_test, dx=dx, dy=0)
            cnn_acc = net.accuracy(X_sh, y_test)
        shift_curve.append({
            "dx": dx,
            "cnnAcc": round(cnn_acc, 6),
            "mlpAcc": MLP_SHIFT_BASELINE[dx],
        })
        if progress_cb:
            progress_cb(
                phase="evaluating",
                progress=round(0.90 + 0.08 * ((i + 1) / len(SHIFTS)), 3),
                message=f"Shift test dx = {dx:+d} px: CNN {cnn_acc * 100:.1f}% vs MLP {MLP_SHIFT_BASELINE[dx] * 100:.1f}%",
            )

    hand_filters = [
        {
            "name": f["name"],
            "short": f["short"],
            "description": f["description"],
            "kernel": [float(v) for row in f["kernel"] for v in row],
        }
        for f in lesson.HAND_FILTERS
    ]

    counts = net.layer_parameter_counts()
    return {
        "kind": "cnn",
        "params": p.model_dump(),
        "trainSize": int(len(X_train)),
        "testSize": int(len(X_test)),
        "batchesPerEpoch": n_batches,
        "totalUpdates": p.epochs * n_batches,
        "parameterCount": counts["total"],
        "mlpParameterCount": MLP_PARAMETER_COUNT,
        "layerParams": counts,
        "handFilters": hand_filters,
        "shiftCurve": shift_curve,
        "snapshots": snapshots,
        "samples": digits._select_gallery_samples(X_test_flat, y_test, last_te_probs),
        "workedStep": _worked_step(lesson, p, X_train, y_train),
    }
