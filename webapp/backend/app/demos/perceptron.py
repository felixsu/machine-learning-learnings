"""Training trace for lesson 01, using the lesson's own Perceptron class.

Mirrors the lesson's scripts exactly so the numbers match the docs:
  * logic gates (and/or/xor) like logic_gates.py: weights start at 0, lr 1
  * iris like train_iris.py: seeded shuffle, 80/20 split, random start
"""

import random
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from ..lesson_loader import lesson_path, load

FOLDER = "01-perceptron-1958"
IRIS_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
IRIS_LABELS = {"setosa": 0, "versicolor": 1}


class Params(BaseModel):
    dataset: Literal["and", "or", "xor", "iris"] = "and"
    features: list[Literal["sepal_length", "sepal_width", "petal_length", "petal_width"]] = \
        Field(default=["sepal_length", "petal_length"], min_length=2, max_length=2)
    lr: Optional[float] = Field(default=None, gt=0, le=10)
    epochs: Optional[int] = Field(default=None, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=1_000_000)
    init: Optional[Literal["zeros", "random"]] = None

    @model_validator(mode="after")
    def fill_defaults(self):
        gate = self.dataset != "iris"
        if self.lr is None:
            self.lr = 1.0 if gate else 0.1
        if self.epochs is None:
            self.epochs = 20 if gate else 50
        if self.init is None:
            self.init = "zeros" if gate else "random"
        if self.features[0] == self.features[1]:
            raise ValueError("pick two different features")
        return self


def _load_data(p, perceptron_module):
    if p.dataset == "iris":
        rows = perceptron_module.load_csv(lesson_path(FOLDER, "data", "iris_setosa_versicolor.csv"))
        fx, fy = p.features
        X = [[float(r[fx]), float(r[fy])] for r in rows]
        y = [IRIS_LABELS[r["species"]] for r in rows]
        idx = list(range(len(X)))
        random.Random(p.seed).shuffle(idx)          # same as train_iris.py
        cut = int(len(idx) * 0.8)
        train, test = idx[:cut], idx[cut:]
        xs, ys = [v[0] for v in X], [v[1] for v in X]
        view = {"x": [min(xs) - 0.3, max(xs) + 0.3], "y": [min(ys) - 0.3, max(ys) + 0.3]}
        return ([X[i] for i in train], [y[i] for i in train],
                [X[i] for i in test], [y[i] for i in test],
                [fx, fy], ["setosa", "versicolor"], view)
    rows = perceptron_module.load_csv(lesson_path(FOLDER, "data", f"{p.dataset}.csv"))
    X = [[float(r["x1"]), float(r["x2"])] for r in rows]
    y = [int(r["label"]) for r in rows]
    view = {"x": [-0.5, 1.5], "y": [-0.5, 1.5]}
    return X, y, [], [], ["x1", "x2"], ["0", "1"], view


def _weighted_sum(w, b, x):
    total = b                       # same order of additions as Perceptron.weighted_sum
    for wi, xi in zip(w, x):
        total += wi * xi
    return total


def _accuracy(w, b, X, y):
    if not X:
        return None
    return sum(1 for x, t in zip(X, y) if (1 if _weighted_sum(w, b, x) >= 0 else 0) == t) / len(X)


def trace(p: Params):
    lesson = load(FOLDER, "perceptron.py")
    X_train, y_train, X_test, y_test, feature_names, class_names, view = _load_data(p, lesson)

    if p.init == "zeros":
        model = lesson.Perceptron(n_inputs=2, learning_rate=p.lr)
        model.weights = [0.0, 0.0]
    else:
        model = lesson.Perceptron(n_inputs=2, learning_rate=p.lr, seed=p.seed)

    initial = {"w": list(model.weights), "b": model.bias}
    state = {"w": list(model.weights), "b": model.bias, "count": 0}
    steps, epoch_ends = [], []
    n = len(X_train)

    def on_step(epoch, x, target, prediction, perceptron):
        k = state["count"] % n
        state["count"] += 1
        error = target - prediction
        before = {"w": state["w"], "b": state["b"]}
        after = {"w": list(perceptron.weights), "b": perceptron.bias}
        steps.append({
            "i": state["count"], "epoch": epoch, "k": k, "x": list(x), "target": target,
            "sum": _weighted_sum(before["w"], before["b"], x),
            "prediction": prediction, "error": error,
            "before": before,
            "delta": {"w": [p.lr * error * xi for xi in x] if error else [0.0] * len(x),
                      "b": p.lr * error if error else 0.0},
            "after": after,
        })
        state["w"], state["b"] = after["w"], after["b"]
        if k == n - 1:
            epoch_ends.append(after)

    history = model.train(X_train, y_train, epochs=p.epochs, on_step=on_step)

    epochs = []
    for e, (mistakes, end) in enumerate(zip(history, epoch_ends), start=1):
        epochs.append({
            "epoch": e, "mistakes": mistakes, "w": end["w"], "b": end["b"],
            "trainAccuracy": _accuracy(end["w"], end["b"], X_train, y_train),
            "testAccuracy": _accuracy(end["w"], end["b"], X_test, y_test),
        })

    points = ([{"x": x, "label": t, "split": "train"} for x, t in zip(X_train, y_train)] +
              [{"x": x, "label": t, "split": "test"} for x, t in zip(X_test, y_test)])
    return {
        "kind": "perceptron",
        "params": p.model_dump(),
        "featureNames": feature_names,
        "classNames": class_names,
        "view": view,
        "points": points,
        "trainSize": n,
        "initial": initial,
        "steps": steps,
        "epochs": epochs,
        "converged": bool(history) and history[-1] == 0,
    }
