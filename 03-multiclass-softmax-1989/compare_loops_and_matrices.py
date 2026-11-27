"""
Rosetta Stone: Plain Python `for` loops vs. NumPy Matrix Multiplication (`@`).

Runs ONE mini-batch of 4 Iris flowers (`B = 4`, `D = 2` inputs, `H = 4` hidden
neurons, `K = 3` classes) through BOTH:
  1. `SoftmaxNetwork`       (plain Python `for` loops in `softmax_mlp.py`)
  2. `MatrixSoftmaxNetwork` (NumPy `@` and `.T` in `matrix_mlp.py`)

starting from bit-for-bit identical weights, prints every intermediate table
with its matrix shape, explains why `.T` (transpose) appears in backprop, and
verifies that every updated weight agrees to better than 1e-12!

Run:
    python3 compare_loops_and_matrices.py
"""

import os
import random
import time
import numpy as np

from matrix_mlp import MatrixSoftmaxNetwork
from softmax_mlp import SoftmaxNetwork, load_csv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "iris_all_three.csv")
SPECIES = ["setosa", "versicolor", "virginica"]
SPECIES_TO_ID = {s: i for i, s in enumerate(SPECIES)}


def fmt_matrix(arr, indent="     "):
    arr2d = np.atleast_2d(arr)
    lines = []
    for row in arr2d:
        lines.append(indent + "[" + ", ".join(f"{v:+8.4f}" for v in row) + "]")
    return "\n".join(lines)


def main():
    rows = load_csv(DATA_PATH)
    X_all = [[float(r["petal_length"]), float(r["petal_width"])] for r in rows]
    y_all = [SPECIES_TO_ID[r["species"]] for r in rows]

    rng = random.Random(42)
    idx = list(range(len(X_all)))
    rng.shuffle(idx)
    X_train = [X_all[i] for i in idx[:120]]
    y_train = [y_all[i] for i in idx[:120]]

    # Pick a compact 4-flower mini-batch containing all 3 species so every table fits on screen
    batch_ids = [0, 1, 2, 3]
    Xb = [X_train[k] for k in batch_ids]
    yb = [y_train[k] for k in batch_ids]

    plain = SoftmaxNetwork(n_inputs=2, n_hidden=4, n_classes=3, learning_rate=0.25, seed=1)
    mat = MatrixSoftmaxNetwork.from_plain_network(plain)

    print("=" * 78)
    print(" ROSETTA STONE: Plain Python Loops  ==  NumPy Matrix Multiplication (`@`)")
    print("=" * 78)
    print(" Mini-batch of B = 4 Iris flowers, D = 2 inputs, H = 4 hidden, K = 3 classes:\n")
    for b, (x, c) in enumerate(zip(Xb, yb)):
        print(f"   row {b}: x = [{x[0]:.1f}, {x[1]:.1f}]   true class = {c} ({SPECIES[c]})")

    p_info = plain.train_batch(Xb, yb)
    m_info = mat.train_batch(Xb, yb)

    print("\n 1) FORWARD PASS SHAPES:")
    print("    X_batch (4, 2)  @  w_hidden (2, 4)  +  b_hidden (4,)  -->  H (4, 4)")
    print("    H       (4, 4)  @  w_out    (4, 3)  +  b_out    (3,)  -->  P (4, 3) via softmax")
    print("\n    Predicted probabilities P (shape 4 x 3 — each row adds up to 1.0000):")
    print(fmt_matrix(m_info["probs"]))

    print("\n 2) MINI-BATCH BLAME: `delta_out = (P - one_hot(y)) / B`  (shape 4 x 3)")
    print("    Dividing by B = 4 averages the nudge across the 4 flowers so learning_rate")
    print("    means the same step size whether B = 1, 4, 16, or 64:")
    print(fmt_matrix(m_info["delta_out"]))

    print("\n 3) WHY `.T` (TRANSPOSE) APPEARS IN BACKPROP:")
    print("    a) Passing blame backward: `delta_hidden = (delta_out @ w_out.T) * H * (1 - H)`")
    print("       delta_out has shape (4, 3) and w_out has shape (4, 3).")
    print("       Flipping w_out to w_out.T (3, 4) lines up the 3 classes: (4, 3) @ (3, 4) -> (4, 4)!")
    print("    b) Summing gradients across the 4 flowers: `grad_w_hidden = X_batch.T @ delta_hidden`")
    print("       X_batch.T is (2, 4) and delta_hidden is (4, 4): multiplying across B = 4")
    print("       automatically adds all 4 flowers' weight nudges into a (2, 4) gradient table!")

    diffs = {
        "loss": abs(p_info["loss"] - m_info["loss"]),
        "hidden": float(np.max(np.abs(np.asarray(p_info["hidden_list"]) - m_info["hidden"]))),
        "probs": float(np.max(np.abs(np.asarray(p_info["probs_list"]) - m_info["probs"]))),
        "w_hidden (after update)": float(np.max(np.abs(np.asarray(plain.w_hidden).T - mat.w_hidden))),
        "b_hidden (after update)": float(np.max(np.abs(np.asarray(plain.b_hidden) - mat.b_hidden))),
        "w_out    (after update)": float(np.max(np.abs(np.asarray(plain.w_out).T - mat.w_out))),
        "b_out    (after update)": float(np.max(np.abs(np.asarray(plain.b_out) - mat.b_out))),
    }

    print("\n 4) EXACT NUMERICAL AGREEMENT (Plain Python Loops vs. NumPy `@`):")
    for name, diff in diffs.items():
        print(f"    max |python - numpy| for {name:<24} = {diff:.3e}")
        assert diff < 1e-12, f"Mismatch in {name}: {diff}"
    print("    [OK] Every activation, blame, and updated weight matches to < 1e-12!")

    # Compare batch sizes 1, 16, and 120 on 200 epochs of Iris
    print("\n 5) WHY MINI-BATCHES? Comparing batch_size = 1, 16, and 120 over 200 epochs:")
    print("    Batch size | Updates / epoch | Final loss | Time (200 epochs)")
    print("    -----------+-----------------+------------+------------------")
    X_np = np.asarray(X_train, dtype=np.float64)
    y_np = np.asarray(y_train, dtype=np.int64)
    for bsz in (1, 16, 120):
        m = MatrixSoftmaxNetwork(2, 6, 3, learning_rate=0.25, seed=1)
        t0 = time.perf_counter()
        hist = m.train(X_np, y_np, epochs=200, batch_size=bsz, shuffle_seed=1)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_upd = (len(X_np) + bsz - 1) // bsz
        print(f"    {bsz:10d} | {n_upd:15d} |   {hist[-1]:8.4f} | {dt_ms:10.1f} ms")


if __name__ == "__main__":
    main()
