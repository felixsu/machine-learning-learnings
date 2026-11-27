"""Training trace for lesson 02, using the lesson's own NeuralNetwork class.

Mirrors the lesson's scripts exactly so the numbers match the docs:
  * xor like train_xor.py: fixed example order, no shuffling
  * circle like train_circle.py: seed-42 80/20 split, reshuffled every epoch

Weights are sent as one flat list per snapshot, in the order of
`param_names()`:  h1.w1, h1.w2, h1.b, h2.w1, ..., out.w_h1, ..., out.b
"""

import random
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from ..lesson_loader import lesson_path, load

FOLDER = "02-multilayer-backprop-1986"
MAX_TOTAL_STEPS = 400_000      # epochs × training examples; keeps a request under a few seconds
STEP_RESOLUTION_LIMIT = 25_000  # above this, the trace keeps one snapshot per epoch


class Params(BaseModel):
    dataset: Literal["xor", "circle"] = "xor"
    hidden: Optional[int] = Field(default=None, ge=1, le=16)
    lr: Optional[float] = Field(default=None, gt=0, le=10)
    epochs: Optional[int] = Field(default=None, ge=1, le=10_000)
    seed: int = Field(default=1, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def fill_defaults(self):
        xor = self.dataset == "xor"
        if self.hidden is None:
            self.hidden = 2 if xor else 6
        if self.lr is None:
            self.lr = 1.0 if xor else 0.5
        if self.epochs is None:
            self.epochs = 5000 if xor else 1000
        return self


class StepRequest(BaseModel):
    params: Params
    i: int = Field(ge=1)


def _load_data(p, lesson):
    if p.dataset == "xor":
        rows = lesson.load_csv(lesson_path(FOLDER, "data", "xor.csv"))
        X = [[float(r["x1"]), float(r["x2"])] for r in rows]
        y = [int(r["label"]) for r in rows]
        return X, y, [], [], ["x1", "x2"], ["0", "1"], {"x": [-0.5, 1.5], "y": [-0.5, 1.5]}, None
    rows = lesson.load_csv(lesson_path(FOLDER, "data", "circle.csv"))
    X = [[float(r["x"]), float(r["y"])] for r in rows]
    y = [int(r["label"]) for r in rows]
    idx = list(range(len(X)))
    random.Random(42).shuffle(idx)                  # same split as train_circle.py
    cut = int(len(idx) * 0.8)
    train, test = idx[:cut], idx[cut:]
    return ([X[i] for i in train], [y[i] for i in train],
            [X[i] for i in test], [y[i] for i in test],
            ["x", "y"], ["outside", "inside"], {"x": [-1.0, 1.0], "y": [-1.0, 1.0]}, 0.7)


def param_names(hidden, inputs):
    names = []
    for j in range(1, hidden + 1):
        names += [f"h{j}.w_{inputs[0]}", f"h{j}.w_{inputs[1]}", f"h{j}.b"]
    names += [f"out.w_h{j}" for j in range(1, hidden + 1)] + ["out.b"]
    return names


def flatten(net, digits=None):
    flat = []
    for w, b in zip(net.w_hidden, net.b_hidden):
        flat += [*w, b]
    flat += [*net.w_out, net.b_out]
    return [round(v, digits) for v in flat] if digits is not None else flat


def structured(net):
    return {"wHidden": [list(w) for w in net.w_hidden], "bHidden": list(net.b_hidden),
            "wOut": list(net.w_out), "bOut": net.b_out}


def _setup(p):
    lesson = load(FOLDER, "mlp.py")
    data = _load_data(p, lesson)
    X_train = data[0]
    total = p.epochs * len(X_train)
    if total > MAX_TOTAL_STEPS:
        raise ValueError(f"epochs × training examples = {total:,} is too much; "
                         f"keep it under {MAX_TOTAL_STEPS:,}")
    net = lesson.NeuralNetwork(2, p.hidden, learning_rate=p.lr, seed=p.seed)
    shuffle_seed = p.seed if p.dataset == "circle" else None
    return lesson, data, net, shuffle_seed


def trace(p: Params):
    lesson, (X_train, y_train, X_test, y_test, inputs, classes, view, radius), net, shuffle_seed = _setup(p)
    total = p.epochs * len(X_train)
    per_step = total <= STEP_RESOLUTION_LIMIT

    initial = flatten(net, 6)
    steps, epochs = [], []
    # Accuracy needs a forward pass over every point, so measure it at most ~1000 times per run.
    accuracy_every = max(1, -(-p.epochs // 1000))
    counter = {"i": 0}

    def on_step(epoch, k, info, network):
        counter["i"] += 1
        if per_step:
            steps.append({"i": counter["i"], "epoch": epoch, "k": k,
                          "out": round(info["out"], 6), "loss": round(info["loss"], 6),
                          "w": flatten(network, 6)})

    def on_epoch(epoch, loss):
        measure = epoch % accuracy_every == 0 or epoch in (1, p.epochs)
        epochs.append({
            "epoch": epoch, "loss": loss,
            "trainAccuracy": net.accuracy(X_train, y_train) if measure else None,
            "testAccuracy": net.accuracy(X_test, y_test) if measure and X_test else None,
            "w": flatten(net, 6),
        })

    net.train(X_train, y_train, epochs=p.epochs, shuffle_seed=shuffle_seed,
              on_epoch=on_epoch, on_step=on_step)

    points = ([{"x": x, "label": t, "split": "train"} for x, t in zip(X_train, y_train)] +
              [{"x": x, "label": t, "split": "test"} for x, t in zip(X_test, y_test)])
    return {
        "kind": "mlp",
        "params": p.model_dump(),
        "inputNames": inputs,
        "classNames": classes,
        "view": view,
        "trueRadius": radius,
        "points": points,
        "trainSize": len(X_train),
        "hidden": p.hidden,
        "paramNames": param_names(p.hidden, inputs),
        "initial": initial,
        "resolution": "step" if per_step else "epoch",
        "totalSteps": total,
        "steps": steps,
        "epochs": epochs,
    }


class _Stop(Exception):
    pass


def step_detail(p: Params, i: int):
    """Every number in learning step i (1-based), like `train_xor.py --trace`."""
    lesson, (X_train, y_train, *_), net, shuffle_seed = _setup(p)
    total = p.epochs * len(X_train)
    if i > total:
        raise ValueError(f"step {i} is beyond the last step ({total})")

    found = {"before": structured(net) if i == 1 else None}
    counter = {"i": 0}

    def on_step(epoch, k, info, network):
        counter["i"] += 1
        if counter["i"] == i - 1:
            found["before"] = structured(network)
        elif counter["i"] == i:
            _, out_after = network.forward(X_train[k])
            found.update(epoch=epoch, k=k, info=info, after=structured(network), out_after=out_after)
            raise _Stop

    try:
        net.train(X_train, y_train, epochs=p.epochs, shuffle_seed=shuffle_seed, on_step=on_step)
    except _Stop:
        pass

    info = found["info"]
    return {
        "i": i, "epoch": found["epoch"], "k": found["k"],
        "x": X_train[found["k"]], "target": y_train[found["k"]], "lr": p.lr,
        "before": found["before"], "after": found["after"],
        "hidden": info["hidden"], "out": info["out"], "loss": info["loss"],
        "deltaOut": info["delta_out"], "deltaHidden": info["delta_hidden"],
        "outAfter": found["out_after"],
    }
