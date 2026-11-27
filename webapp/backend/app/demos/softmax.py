"""Training trace builder for Lesson 03 (Multi-class networks, softmax & mini-batches).

Imports and runs `03-multiclass-softmax-1989/softmax_mlp.py` directly via
`lesson_loader.load` so every probability, blame vector, weight update,
confusion matrix, and accuracy number matches the CLI scripts and docs.
"""

import random
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from ..lesson_loader import lesson_path, load

FOLDER = "03-multiclass-softmax-1989"
MAX_EXAMPLE_VISITS = 250_000   # epochs * training_examples upper bound
STEP_RESOLUTION_LIMIT = 4_000  # keep per-mini-batch snapshots up to 4,000 updates

SPECIES = ["setosa", "versicolor", "virginica"]
SPECIES_TO_ID = {name: i for i, name in enumerate(SPECIES)}
ZONES = ["core", "ring", "outer"]


class Params(BaseModel):
    dataset: Literal["iris", "zones"] = "iris"
    loss_mode: Literal["cross_entropy", "mse"] = "cross_entropy"
    init_mode: Literal["scaled", "wide"] = "scaled"
    hidden: Optional[int] = Field(default=None, ge=0, le=12)
    batch_size: Literal[1, 4, 16, 120] = 16
    lr: Optional[float] = Field(default=None, gt=0, le=5.0)
    epochs: Optional[int] = Field(default=None, ge=1, le=1500)
    seed: int = Field(default=1, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def fill_defaults(self):
        is_iris = self.dataset == "iris"
        if self.hidden is None:
            self.hidden = 6 if is_iris else 8
        if self.lr is None:
            self.lr = 0.1 if is_iris else 0.8
        if self.epochs is None:
            self.epochs = 400 if is_iris else 600
        return self


class StepRequest(BaseModel):
    params: Params
    i: int = Field(ge=1)


class GridParams(BaseModel):
    hidden: int = Field(default=6, ge=0, le=12)
    train_size: Literal[6, 18, 60, 180] = 180
    batch_size: Literal[6, 16, 60] = 16
    lr: float = Field(default=0.5, gt=0, le=5.0)
    epochs: int = Field(default=150, ge=1, le=400)
    seed: int = Field(default=1, ge=0, le=1_000_000)


def _load_data(p: Params, lesson):
    if p.dataset == "iris":
        rows = lesson.load_csv(lesson_path(FOLDER, "data", "iris_all_three.csv"))
        X = [[float(r["petal_length"]), float(r["petal_width"])] for r in rows]
        y = [SPECIES_TO_ID[r["species"]] for r in rows]
        idx = list(range(len(X)))
        random.Random(42).shuffle(idx)
        cut = int(len(idx) * 0.8)  # 120 train, 30 test
        tr, te = idx[:cut], idx[cut:]
        return (
            [X[i] for i in tr],
            [y[i] for i in tr],
            [X[i] for i in te],
            [y[i] for i in te],
            ["petal_length", "petal_width"],
            SPECIES,
            {"x": [0.7, 7.2], "y": [-0.1, 2.7]},
            [],
        )

    rows = lesson.load_csv(lesson_path(FOLDER, "data", "three_zones.csv"))
    X = [[float(r["x"]), float(r["y"])] for r in rows]
    y = [int(r["zone"]) for r in rows]
    idx = list(range(len(X)))
    random.Random(42).shuffle(idx)
    cut = int(len(idx) * 0.8)  # 192 train, 48 test
    tr, te = idx[:cut], idx[cut:]
    return (
        [X[i] for i in tr],
        [y[i] for i in tr],
        [X[i] for i in te],
        [y[i] for i in te],
        ["x", "y"],
        ZONES,
        {"x": [-1.0, 1.0], "y": [-1.0, 1.0]},
        [0.42, 0.78],
    )


def param_names(hidden: int, inputs: list[str], classes: list[str]) -> list[str]:
    names: list[str] = []
    if hidden == 0:
        for cname in classes:
            names += [f"{cname}.w_{inputs[0]}", f"{cname}.w_{inputs[1]}", f"{cname}.b"]
        return names

    for j in range(1, hidden + 1):
        names += [f"h{j}.w_{inputs[0]}", f"h{j}.w_{inputs[1]}", f"h{j}.b"]
    for cname in classes:
        names += [f"{cname}.w_h{j}" for j in range(1, hidden + 1)] + [f"{cname}.b"]
    return names


def flatten(model, hidden: int, digits: Optional[int] = None) -> list[float]:
    flat: list[float] = []
    if hidden > 0:
        for w, b in zip(model.w_hidden, model.b_hidden):
            flat += [*w, b]
    for w, b in zip(model.w_out, model.b_out):
        flat += [*w, b]
    return [round(v, digits) for v in flat] if digits is not None else flat


def structured(model, hidden: int) -> dict:
    return {
        "wHidden": [list(w) for w in model.w_hidden] if hidden > 0 else [],
        "bHidden": list(model.b_hidden) if hidden > 0 else [],
        "wOut": [list(w) for w in model.w_out],
        "bOut": list(model.b_out),
    }


def _setup(p: Params):
    lesson = load(FOLDER, "softmax_mlp.py")
    data = _load_data(p, lesson)
    X_train = data[0]
    total_visits = p.epochs * len(X_train)
    if total_visits > MAX_EXAMPLE_VISITS:
        raise ValueError(
            f"epochs × training examples = {total_visits:,} exceeds limit ({MAX_EXAMPLE_VISITS:,}); "
            "reduce epochs."
        )
    if p.hidden == 0:
        model = lesson.LinearSoftmax(
            2, 3, learning_rate=p.lr, seed=p.seed, loss_mode=p.loss_mode, init_mode=p.init_mode
        )
    else:
        model = lesson.SoftmaxNetwork(
            2, p.hidden, 3, learning_rate=p.lr, seed=p.seed, loss_mode=p.loss_mode, init_mode=p.init_mode
        )
    return lesson, data, model


def trace(p: Params):
    lesson, (X_train, y_train, X_test, y_test, inputs, classes, view, guide_radii), model = _setup(p)
    n_train = len(X_train)
    batches_per_epoch = (n_train + p.batch_size - 1) // p.batch_size
    total_updates = p.epochs * batches_per_epoch
    per_step = total_updates <= STEP_RESOLUTION_LIMIT

    initial = flatten(model, p.hidden, 6)
    initial_cm = lesson.confusion_matrix(y_test, [model.predict(x) for x in X_test], 3)
    initial_train_acc = model.accuracy(X_train, y_train)
    initial_test_acc = model.accuracy(X_test, y_test)
    initial_loss = model.loss(X_train, y_train)

    steps, epochs = [], []
    eval_every = max(1, -(-p.epochs // 400))
    counter = {"i": 0}
    last_cm = [row[:] for row in initial_cm]

    def on_batch(epoch, b_idx, _n_batches, batch_ids, info, m):
        counter["i"] += 1
        if per_step:
            steps.append({
                "i": counter["i"],
                "epoch": epoch,
                "batchIndex": b_idx,
                "batchIds": list(batch_ids[:16]),  # cap highlighted rings cleanly for full-batch mode
                "batchSize": len(batch_ids),
                "loss": round(info["loss"], 6),
                "w": flatten(m, p.hidden, 6),
            })

    def on_epoch(epoch, avg_loss, m):
        nonlocal last_cm
        measure = epoch % eval_every == 0 or epoch in (1, p.epochs)
        if measure:
            tr_acc = round(m.accuracy(X_train, y_train), 6)
            te_preds = [m.predict(x) for x in X_test]
            te_acc = round(sum(1 for pred, t in zip(te_preds, y_test) if pred == t) / len(y_test), 6)
            last_cm = lesson.confusion_matrix(y_test, te_preds, 3)
        else:
            tr_acc = None
            te_acc = None
        epochs.append({
            "epoch": epoch,
            "loss": round(avg_loss, 6),
            "trainAccuracy": tr_acc,
            "testAccuracy": te_acc,
            "confusion": last_cm,
            "w": flatten(m, p.hidden, 6),
        })

    model.train(
        X_train,
        y_train,
        epochs=p.epochs,
        batch_size=p.batch_size,
        shuffle_seed=p.seed,
        on_epoch=on_epoch,
        on_batch=on_batch,
    )

    points = (
        [{"x": x, "label": t, "split": "train"} for x, t in zip(X_train, y_train)]
        + [{"x": x, "label": t, "split": "test"} for x, t in zip(X_test, y_test)]
    )
    return {
        "kind": "softmax",
        "params": p.model_dump(),
        "inputNames": inputs,
        "classNames": classes,
        "view": view,
        "guideRadii": guide_radii,
        "points": points,
        "trainSize": n_train,
        "testSize": len(X_test),
        "hidden": p.hidden,
        "batchesPerEpoch": batches_per_epoch,
        "totalUpdates": total_updates,
        "paramNames": param_names(p.hidden, inputs, classes),
        "initial": initial,
        "initialStats": {
            "loss": round(initial_loss, 6),
            "trainAccuracy": round(initial_train_acc, 6),
            "testAccuracy": round(initial_test_acc, 6),
            "confusion": initial_cm,
        },
        "resolution": "step" if per_step else "epoch",
        "steps": steps,
        "epochs": epochs,
    }


class _Stop(Exception):
    pass


def step_detail(p: Params, i: int):
    """Exact Python numbers for mini-batch update `i` (1-based)."""
    lesson, (X_train, y_train, *_), model = _setup(p)
    batches_per_epoch = (len(X_train) + p.batch_size - 1) // p.batch_size
    total_updates = p.epochs * batches_per_epoch
    if i > total_updates:
        raise ValueError(f"step {i} is beyond the last update ({total_updates})")

    found = {"before": structured(model, p.hidden) if i == 1 else None}
    counter = {"i": 0}

    def on_batch(epoch, b_idx, n_batches, batch_ids, info, m):
        counter["i"] += 1
        if counter["i"] == i - 1:
            found["before"] = structured(m, p.hidden)
        elif counter["i"] == i:
            Xb = [X_train[k] for k in batch_ids]
            yb = [y_train[k] for k in batch_ids]
            _, probs_after_0 = m.forward(Xb[0])
            batch_loss_after = m.loss(Xb, yb)
            found.update(
                epoch=epoch,
                b_idx=b_idx,
                n_batches=n_batches,
                batch_ids=batch_ids,
                info=info,
                after=structured(m, p.hidden),
                probs_after_0=probs_after_0,
                batch_loss_after=batch_loss_after,
            )
            raise _Stop

    try:
        model.train(
            X_train,
            y_train,
            epochs=p.epochs,
            batch_size=p.batch_size,
            shuffle_seed=p.seed,
            on_batch=on_batch,
        )
    except _Stop:
        pass

    info = found["info"]
    batch_ids = found["batch_ids"]
    k0 = batch_ids[0]
    y0 = y_train[k0]
    preview = []
    for pos in range(min(4, len(batch_ids))):
        kp = batch_ids[pos]
        preview.append({
            "k": kp,
            "x": X_train[kp],
            "target": y_train[kp],
            "probs": info["probs_list"][pos],
            "deltaOut": info["delta_out_list"][pos],
        })

    return {
        "i": i,
        "epoch": found["epoch"],
        "batchIndex": found["b_idx"],
        "batchesPerEpoch": found["n_batches"],
        "batchSize": len(batch_ids),
        "batchIds": list(batch_ids[:16]),
        "k": k0,
        "x": X_train[k0],
        "target": y0,
        "oneHot": lesson.one_hot_row(y0, 3),
        "lr": p.lr,
        "lossMode": p.loss_mode,
        "before": found["before"],
        "after": found["after"],
        "hidden": info["hidden_list"][0],
        "zOut": info["z_out_list"][0],
        "probs": info["probs_list"][0],
        "exampleLoss": model.example_loss(info["probs_list"][0], y0),
        "deltaOut": info["delta_out_list"][0],
        "avgDeltaOut": info["avg_delta_out"],
        "deltaHidden": info["delta_hidden_list"][0],
        "batchLossBefore": info["loss"],
        "batchLossAfter": found["batch_loss_after"],
        "probsAfter": found["probs_after_0"],
        "batchPreview": preview,
    }


def grid_trace(p: GridParams):
    """Train the 15-input (3x5 pixel grid) bridge network and record epoch snapshots."""
    import numpy as np

    plain_lesson = load(FOLDER, "softmax_mlp.py")
    mat_lesson = load(FOLDER, "matrix_mlp.py")
    grid_lesson = load(FOLDER, "tiny_grid_bridge.py")

    (X_train_full, y_train_full), (X_test, y_test) = grid_lesson.make_tiny_dataset()
    X_train, y_train = grid_lesson.select_train_subset(X_train_full, y_train_full, p.train_size)
    eff_batch = min(p.batch_size, len(X_train))

    is_linear = p.hidden == 0
    model = (
        mat_lesson.LinearMatrixSoftmax(15, 3, learning_rate=p.lr, seed=p.seed)
        if is_linear
        else mat_lesson.MatrixSoftmaxNetwork(15, p.hidden, 3, learning_rate=p.lr, seed=p.seed)
    )

    def snap(epoch_num: int):
        tr_loss = round(model.loss(X_train, y_train), 6)
        te_loss = round(model.loss(X_test, y_test), 6)
        tr_acc = round(model.accuracy(X_train, y_train), 6)
        te_preds = [int(v) for v in model.predict(X_test)]
        te_acc = round(model.accuracy(X_test, y_test), 6)
        cm = plain_lesson.confusion_matrix([int(v) for v in y_test], te_preds, 3)
        return {
            "epoch": epoch_num,
            "trainLoss": tr_loss,
            "testLoss": te_loss,
            "trainAccuracy": tr_acc,
            "testAccuracy": te_acc,
            "confusion": cm,
            "wHidden": [] if is_linear else np.round(model.w_hidden, 5).tolist(),
            "bHidden": [] if is_linear else np.round(model.b_hidden, 5).tolist(),
            "wOut": np.round(model.w_out, 5).tolist(),
            "bOut": np.round(model.b_out, 5).tolist(),
        }

    snapshots = [snap(0)]

    def on_epoch(ep, _avg_loss, _m):
        snapshots.append(snap(ep))

    model.train(
        X_train,
        y_train,
        epochs=p.epochs,
        batch_size=eff_batch,
        shuffle_seed=p.seed,
        on_epoch=on_epoch,
    )

    # Pick 4 unseen test samples per digit (prioritising any misclassified ones so users can inspect them)
    final_preds = model.predict(X_test)
    samples = []
    for d in (0, 1, 2):
        ids_d = [i for i in range(len(y_test)) if int(y_test[i]) == d]
        wrong_d = [i for i in ids_d if int(final_preds[i]) != d]
        right_d = [i for i in ids_d if int(final_preds[i]) == d]
        for idx in (wrong_d + right_d)[:4]:
            samples.append({
                "testIndex": int(idx),
                "label": int(y_test[idx]),
                "pixels": np.round(X_test[idx], 2).tolist(),
            })

    n_params = 15 * 3 + 3 if is_linear else 15 * p.hidden + p.hidden + p.hidden * 3 + 3
    prototypes = [grid_lesson.rows_to_vec(grid_lesson.PROTOTYPES[d]).tolist() for d in (0, 1, 2)]

    return {
        "kind": "tiny_grid",
        "params": p.model_dump(),
        "hidden": p.hidden,
        "trainSize": int(len(X_train)),
        "testSize": int(len(X_test)),
        "effectiveBatchSize": int(eff_batch),
        "parameterCount": int(n_params),
        "prototypes": prototypes,
        "samples": samples,
        "snapshots": snapshots,
    }
