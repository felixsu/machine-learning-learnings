"""
Experiment 2: Train TinyLeNet (a 2-conv CNN) from scratch on MNIST in pure NumPy.

Architecture (5,142 parameters — 15.5x fewer than Lesson 04's 79,510-weight MLP):
    Input  (1, 28, 28)
      -> Conv1 (6 filters of 5x5) + ReLU -> MaxPool (2x2) -> (6, 12, 12)
      -> Conv2 (16 filters of 6x5x5) + ReLU -> MaxPool (2x2) -> (16, 4, 4)
      -> Flatten (256) -> FC (256 -> 10) + Softmax

Run:
    python3 train_cnn.py                         # default: 60,000 train images, 6 epochs (98.52% test)
    python3 train_cnn.py --trace --check-grad    # step-1 convolution trace + numerical gradient check
    python3 train_cnn.py --train-size 10000      # fast subset (~20s, ~96-97% test)
"""

import argparse
from html import escape as esc
import os
import time
import numpy as np

from cnn import (
    TinyLeNet,
    check_gradients,
    confusion_matrix,
    cross_entropy_loss,
    one_hot,
)
from mnist_data import ascii_digit, ascii_filter, load_mnist_images

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "data", "trained_cnn.npz")


def compute_worked_step(X_train, y_train, lr=0.1, batch_size=64, seed=1):
    """Run mini-batch #1 from fresh weights and return every worked number."""
    net = TinyLeNet(learning_rate=lr, seed=seed)
    order = np.random.default_rng(seed).permutation(len(X_train))
    batch_ids = order[:batch_size]
    X_batch, y_batch = X_train[batch_ids], y_train[batch_ids]
    idx0 = int(batch_ids[0])
    x0 = X_batch[0, 0]
    y0 = int(y_batch[0])

    fwd = net.forward_with_maps(X_batch)
    z1_0 = fwd["z1"][0]      # (6, 24, 24)
    a1_0 = fwd["a1"][0]      # (6, 24, 24)
    p1_0 = fwd["p1"][0]      # (6, 12, 12)
    a2_0 = fwd["a2"][0]      # (16, 8, 8)
    z_out = fwd["z_out"][0]  # (10,)
    probs = fwd["probs"][0]  # (10,)

    # Pick the strongest positive Conv1 activation on Filter 0 so the worked
    # 5x5 dot product clearly lands on real ink!
    f_idx = 0
    best_flat = int(np.argmax(z1_0[f_idx]))
    pr, pc = divmod(best_flat, 24)
    patch = x0[pr:pr + 5, pc:pc + 5]
    filt = net.conv1_w[f_idx, 0]
    bias = float(net.conv1_b[f_idx])
    dot_sum = float(np.sum(patch * filt))
    z_val = float(z1_0[f_idx, pr, pc])
    relu_val = float(a1_0[f_idx, pr, pc])

    # Corresponding 2x2 MaxPool1 block containing (pr, pc)
    pool_r, pool_c = pr // 2, pc // 2
    pool_block = a1_0[f_idx, pool_r * 2:pool_r * 2 + 2, pool_c * 2:pool_c * 2 + 2]
    pool_val = float(p1_0[f_idx, pool_r, pool_c])

    img_loss_before = float(-np.log(np.clip(probs[y0], 1e-12, 1.0)))
    batch_loss_before = cross_entropy_loss(fwd["probs"], y_batch)

    # One mini-batch gradient descent update
    net.train_batch(X_batch, y_batch)
    probs_after_all = net.forward(X_batch)
    probs_after = probs_after_all[0]
    img_loss_after = float(-np.log(np.clip(probs_after[y0], 1e-12, 1.0)))
    batch_loss_after = cross_entropy_loss(probs_after_all, y_batch)

    targets = one_hot([y0], 10)[0]
    return {
        "image_index": idx0,
        "batch_size": int(len(X_batch)),
        "target": y0,
        "lr": float(lr),
        "x0": x0,
        "nonzero_pixels": int(np.sum(x0 > 0)),
        "filter_index": f_idx,
        "patch_row": int(pr),
        "patch_col": int(pc),
        "patch": patch,
        "filter": filt,
        "bias": bias,
        "dot_sum": dot_sum,
        "z_val": z_val,
        "relu_val": relu_val,
        "pool_row": int(pool_r),
        "pool_col": int(pool_c),
        "pool_block": pool_block,
        "pool_val": pool_val,
        "conv1_active_pct": float(np.mean(a1_0 > 0) * 100.0),
        "conv2_active_pct": float(np.mean(a2_0 > 0) * 100.0),
        "z_out": z_out,
        "probs_before": probs,
        "blame": probs - targets,
        "loss_before": img_loss_before,
        "batch_loss_before": batch_loss_before,
        "probs_after": probs_after,
        "loss_after": img_loss_after,
        "batch_loss_after": batch_loss_after,
    }


def print_trace(X_train, y_train, lr, batch_size, seed):
    """Print every step of mini-batch #1 on a single handwritten digit."""
    ws = compute_worked_step(X_train, y_train, lr=lr, batch_size=batch_size, seed=seed)
    y0 = ws["target"]
    pr, pc = ws["patch_row"], ws["patch_col"]

    print("\n" + "=" * 74)
    print(f" TRACE: mini-batch #1 ({ws['batch_size']} images), image #{ws['image_index']} (true digit = {y0})")
    print("=" * 74)
    print(ascii_digit(ws["x0"], indent="   ", wide=True, crop=4))
    print(f"\n 1) INPUT: shape (1, 28, 28) — {ws['nonzero_pixels']} non-zero ink pixels")
    print(f"    He init std for Conv1 (5x5=25 inputs): sqrt(2/25) = {np.sqrt(2.0 / 25.0):.4f}")

    print(f"\n 2) ONE 5x5 CONVOLUTION PATCH: Filter #{ws['filter_index'] + 1} at output cell (row={pr}, col={pc})")
    print("    5x5 image patch (rows "
          f"{pr}..{pr + 4}, cols {pc}..{pc + 4})  *  5x5 filter weights:")
    for r in range(5):
        p_str = " ".join(f"{ws['patch'][r, c]:4.2f}" for c in range(5))
        f_str = " ".join(f"{ws['filter'][r, c]:+5.2f}" for c in range(5))
        print(f"      [{p_str}]   *   [{f_str}]")
    print(f"    Sum of 25 products = {ws['dot_sum']:+.4f},  bias = {ws['bias']:+.4f}  ->  z = {ws['z_val']:+.4f}")
    print(f"    ReLU(z) = max(0, {ws['z_val']:+.4f}) = {ws['relu_val']:.4f}")
    print(f"    Across all 6 Conv1 maps (6x24x24 = 3,456 cells): {ws['conv1_active_pct']:.1f}% stay > 0 after ReLU.")

    pb = ws["pool_block"]
    print(f"\n 3) 2x2 MAX-POOLING at Pool1 cell (row={ws['pool_row']}, col={ws['pool_col']}):")
    print(f"    2x2 window = [[{pb[0, 0]:.4f}, {pb[0, 1]:.4f}], [{pb[1, 0]:.4f}, {pb[1, 1]:.4f}]]"
          f"  ->  max = {ws['pool_val']:.4f}")
    print(f"    Then Conv2 (16 filters of 6x5x5) + ReLU ({ws['conv2_active_pct']:.1f}% active) -> MaxPool2 -> 256 numbers.")

    print("\n 4) FC (256 -> 10) + SOFTMAX + CROSS-ENTROPY BLAME:")
    print("    digit | raw score z | probability | target | blame (prob - target)")
    print("    ------+-------------+-------------+--------+----------------------")
    for d in range(10):
        t = 1 if d == y0 else 0
        mark = " <-- true digit" if d == y0 else ""
        print(f"      {d}   |   {ws['z_out'][d]:+8.4f}  |   {ws['probs_before'][d]:8.4f}  |"
              f"   {t}    |   {ws['blame'][d]:+8.4f}{mark}")

    print(f"\n 5) LOSS & ONE MINI-BATCH UPDATE (batch_size={ws['batch_size']}, lr={ws['lr']}):")
    print(f"    Image #{ws['image_index']} loss : {ws['loss_before']:.4f} -> {ws['loss_after']:.4f} "
          f"(P(digit {y0}): {ws['probs_before'][y0]:.4f} -> {ws['probs_after'][y0]:.4f})")
    print(f"    Batch #1 avg loss  : {ws['batch_loss_before']:.4f} -> {ws['batch_loss_after']:.4f}\n")


def print_confusion_matrix(cm):
    print("    true \\ pred |" + "".join(f"{d:5d}" for d in range(10)) + " | row acc")
    print("    ------------+" + "-" * 50 + "+--------")
    for r in range(10):
        row_total = int(cm[r].sum())
        row_acc = cm[r, r] / row_total if row_total else 0.0
        cells = [f"{'.':>5s}" if int(cm[r, c]) == 0 else f"{int(cm[r, c]):5d}" for c in range(10)]
        print(f"         {r}      |" + "".join(cells) + f" | {row_acc:6.1%}")


def write_learned_filters_svg(net, sample_img, sample_label, out_path):
    """Save the 6 learned 5x5 Conv1 filters alongside their feature maps on a sample digit."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fwd = net.forward_with_maps(sample_img)
    a1 = fwd["a1"][0]  # (6, 24, 24)

    width, height = 804, 336
    parts = []
    col_w = 124
    start_x = 30

    for f in range(net.c1):
        cx = start_x + f * col_w
        kernel = net.conv1_w[f, 0]
        scale = float(np.max(np.abs(kernel))) or 1.0

        parts.append(f'<text class="hdr" x="{cx + 52}" y="78" text-anchor="middle">Filter {f + 1}</text>')

        # 5x5 signed kernel (cell = 18 -> 90x90)
        kx, ky = cx + 7, 88
        parts.append(f'<rect class="grid-bg" x="{kx}" y="{ky}" width="90" height="90" rx="3"/>')
        for r in range(5):
            for c in range(5):
                v = float(kernel[r, c]) / scale
                if abs(v) < 0.03:
                    continue
                cls = "pos" if v > 0 else "neg"
                op = min(1.0, abs(v) * 0.92)
                parts.append(
                    f'<rect class="{cls}" x="{kx + c * 18}" y="{ky + r * 18}" '
                    f'width="18" height="18" fill-opacity="{op:.2f}"/>'
                )
        parts.append(f'<rect class="frame" x="{kx}" y="{ky}" width="90" height="90" rx="3"/>')
        parts.append(f'<text class="cap" x="{cx + 52}" y="194" text-anchor="middle">b = {net.conv1_b[f]:+.2f}</text>')

        # 24x24 ReLU feature map on sample digit (cell = 4 -> 96x96)
        mx, my = cx + 4, 208
        fmap = a1[f]
        hi = float(fmap.max()) or 1.0
        parts.append(f'<rect class="grid-bg" x="{mx}" y="{my}" width="96" height="96" rx="3"/>')
        for r in range(24):
            for c in range(24):
                v = float(np.clip(fmap[r, c] / hi, 0.0, 1.0))
                if v < 0.04:
                    continue
                parts.append(
                    f'<rect class="ink" x="{mx + c * 4}" y="{my + r * 4}" '
                    f'width="4" height="4" fill-opacity="{v:.2f}"/>'
                )
        parts.append(f'<rect class="frame" x="{mx}" y="{my}" width="96" height="96" rx="3"/>')
        parts.append(f'<text class="cap" x="{cx + 52}" y="320" text-anchor="middle">max {hi:.2f}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Six learned 5x5 Conv1 filters and their feature maps">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #dddcd6;
    --ink: #0b0b0b; --muted: #52514e; --pos: #2a78d6; --neg: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #353532;
      --ink: #f0efec; --muted: #c3c2b7; --pos: #3987e5; --neg: #e66767;
    }}
  }}
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .hdr {{ font-size: 12.5px; font-weight: 700; fill: var(--ink); }}
  .cap {{ font-size: 11px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grid-bg {{ fill: var(--canvas); }}
  .frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .ink {{ fill: var(--ink); }}
  .pos {{ fill: var(--pos); }}
  .neg {{ fill: var(--neg); }}
</style>
<text class="title" x="30" y="28">{esc("Learned Conv1 filters (top: 5 × 5 weights) and their ReLU feature maps (bottom)")}</text>
<text class="sub" x="30" y="48">{esc(f"Each filter started as random noise and evolved into an oriented edge detector (shown on test digit '{sample_label}').")}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def write_confusion_svg(cm, test_acc, subtitle, out_path):
    """Save the 10x10 confusion matrix on 10,000 test digits as SVG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cell = 44
    left, top = 74, 88
    width = left + 10 * cell + 34
    height = top + 10 * cell + 46

    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    max_err = int(off_diag.max()) or 1

    parts = [
        f'<text class="axis" x="{left + 5 * cell}" y="{top - 28}" text-anchor="middle">Predicted digit</text>',
        f'<text class="axis" transform="translate(22,{top + 5 * cell}) rotate(-90)" text-anchor="middle">True digit</text>',
    ]
    for d in range(10):
        parts.append(f'<text class="hdr" x="{left + d * cell + cell / 2}" y="{top - 8}" text-anchor="middle">{d}</text>')
        parts.append(f'<text class="hdr" x="{left - 10}" y="{top + d * cell + cell / 2 + 4}" text-anchor="end">{d}</text>')

    for r in range(10):
        for c in range(10):
            v = int(cm[r, c])
            x, y = left + c * cell, top + r * cell
            parts.append(f'<rect class="cell-bg" x="{x}" y="{y}" width="{cell}" height="{cell}"/>')
            if r == c and v > 0:
                op = 0.14 + 0.24 * (v / max(1, int(cm.diagonal().max())))
                parts.append(f'<rect class="diag" x="{x}" y="{y}" width="{cell}" height="{cell}" fill-opacity="{op:.2f}"/>')
            elif r != c and v > 0:
                op = 0.12 + 0.68 * (v / max_err)
                parts.append(f'<rect class="err" x="{x}" y="{y}" width="{cell}" height="{cell}" fill-opacity="{op:.2f}"/>')
            parts.append(f'<rect class="grid" x="{x}" y="{y}" width="{cell}" height="{cell}"/>')
            if v > 0:
                cls = "num-strong" if (r == c or v >= max_err * 0.45) else "num"
                parts.append(f'<text class="{cls}" x="{x + cell / 2}" y="{y + cell / 2 + 4}" text-anchor="middle">{v}</text>')

    mistakes = int(cm.sum() - cm.trace())
    parts.append(
        f'<text class="sub" x="{left}" y="{height - 14}">'
        f'Diagonal = correct ({int(cm.trace()):,} / {int(cm.sum()):,}, {test_acc:.2%}) · '
        f'Red off-diagonal = {mistakes} misclassified test digits</text>'
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="CNN confusion matrix on 10,000 MNIST test digits">
<style>
  svg {{
    --surface: #fcfcfb; --canvas: #f6f5f2; --border: #dddcd6;
    --ink: #0b0b0b; --muted: #52514e; --pos: #2a78d6; --neg: #e34948;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--surface);
  }}
  @media (prefers-color-scheme: dark) {{
    svg {{
      --surface: #1a1a19; --canvas: #121211; --border: #353532;
      --ink: #f0efec; --muted: #c3c2b7; --pos: #3987e5; --neg: #e66767;
    }}
  }}
  .title {{ font-size: 16px; font-weight: 700; fill: var(--ink); }}
  .sub {{ font-size: 12.5px; fill: var(--muted); }}
  .axis {{ font-size: 12.5px; font-weight: 600; fill: var(--muted); }}
  .hdr {{ font-size: 13px; font-weight: 700; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .cell-bg {{ fill: var(--canvas); }}
  .grid {{ fill: none; stroke: var(--border); stroke-width: 1; }}
  .diag {{ fill: var(--pos); }}
  .err {{ fill: var(--neg); }}
  .num {{ font-size: 12px; fill: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .num-strong {{ font-size: 12px; font-weight: 700; fill: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
<text class="title" x="{left}" y="28">{esc("CNN confusion matrix on 10,000 unseen MNIST test digits")}</text>
<text class="sub" x="{left}" y="47">{esc(subtitle)}</text>
{chr(10).join(parts)}
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-size", type=int, default=60000,
                        help="training images to use out of 60,000 (default: 60000; try 10000 for a quick ~20s run)")
    parser.add_argument("--epochs", type=int, default=6, help="passes over the training set (default: 6)")
    parser.add_argument("--lr", type=float, default=0.05, help="learning rate (default: 0.05)")
    parser.add_argument("--batch-size", type=int, default=64, help="images per mini-batch (default: 64)")
    parser.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    parser.add_argument("--trace", action="store_true", help="print a full step-1 convolution + softmax walkthrough")
    parser.add_argument("--check-grad", action="store_true", help="verify analytical backprop with finite differences")
    parser.add_argument("--no-save", action="store_true", help="do not save data/trained_cnn.npz")
    parser.add_argument("--no-svg", action="store_true", help="do not write docs/images/*.svg")
    args = parser.parse_args()

    if args.check_grad:
        print("=" * 74)
        print(" Numerical Gradient Check (analytical backprop vs finite differences)")
        print("=" * 74)
        errs = check_gradients(seed=0)
        for name, rel in errs.items():
            status = "PASS" if rel < 1e-6 else "FAIL"
            print(f"   {name:10s} : max relative error = {rel:.2e}  [{status}]")
        print()

    (X_train_full, y_train_full), (X_test, y_test) = load_mnist_images()
    train_size = max(64, min(len(X_train_full), args.train_size))
    X_train, y_train = X_train_full[:train_size], y_train_full[:train_size]

    if args.trace:
        print_trace(X_train, y_train, lr=args.lr, batch_size=args.batch_size, seed=args.seed)

    net = TinyLeNet(learning_rate=args.lr, seed=args.seed)
    counts = net.layer_parameter_counts()
    n_batches = (len(X_train) + args.batch_size - 1) // args.batch_size

    print("=" * 74)
    print(" Convolutional Neural Network (1989-1998): TinyLeNet in pure NumPy")
    print("=" * 74)
    print(f" Data       : {len(X_train):,} training images, {len(X_test):,} held-out test images")
    print(f" Parameters : {counts['total']:,}  (Conv1: {counts['conv1']:,} · Conv2: {counts['conv2']:,} · FC: {counts['fc']:,})")
    print(f"              -> {79510 / counts['total']:.1f}x fewer weights than Lesson 04's 79,510-weight MLP!")
    print(f" Mini-batch : {args.batch_size} images/step -> {n_batches:,} updates/epoch, lr={args.lr}, seed={args.seed}")
    print(f" Before training: test loss {net.loss(X_test, y_test):.4f}, "
          f"test accuracy {net.accuracy(X_test, y_test):.2%}\n")

    print("    epoch | train loss | test loss | train acc | test acc | elapsed")
    print("    ------+------------+-----------+-----------+----------+--------")

    t0 = time.perf_counter()

    def report(epoch, train_loss, model):
        te_probs = model.forward(X_test)
        te_loss = cross_entropy_loss(te_probs, y_test)
        te_acc = float(np.mean(np.argmax(te_probs, axis=1) == y_test))
        tr_acc = model.accuracy(X_train, y_train)
        elapsed = time.perf_counter() - t0
        print(f"    {epoch:5d} |   {train_loss:8.4f} |  {te_loss:8.4f} |   {tr_acc:6.2%}  |  {te_acc:6.2%}  | {elapsed:5.1f}s")

    net.train(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle_seed=args.seed,
        on_epoch=report,
    )

    elapsed = time.perf_counter() - t0
    te_preds = net.predict(X_test)
    test_acc = float(np.mean(te_preds == y_test))
    cm = confusion_matrix(y_test, te_preds, 10)
    mistakes = int(len(y_test) - cm.trace())

    print(f"\n Finished in {elapsed:.1f}s — Test accuracy: {test_acc:.2%} ({mistakes} mistakes / 10,000)\n")
    print(" Confusion matrix on 10,000 unseen test digits:")
    print_confusion_matrix(cm)

    print("\n Learned Conv1 5x5 filters (after training):")
    for f in range(net.c1):
        print(f"\n   Filter {f + 1} (bias = {net.conv1_b[f]:+.3f}):")
        for line in ascii_filter(net.conv1_w[f, 0]):
            print("     " + line)

    if not args.no_save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        net.save(MODEL_PATH)
        print(f"\n  Saved weights -> {os.path.relpath(MODEL_PATH, HERE)}")

    if not args.no_svg:
        img_dir = os.path.join(HERE, "docs", "images")
        filt_svg = os.path.join(img_dir, "learned_filters.svg")
        cm_svg = os.path.join(img_dir, "confusion_matrix.svg")
        write_learned_filters_svg(net, X_test[4], int(y_test[4]), filt_svg)
        subtitle = (
            f"TinyLeNet ({counts['total']:,} params · {len(X_train):,} train imgs · "
            f"{args.epochs} epochs · lr {args.lr} · seed {args.seed})"
        )
        write_confusion_svg(cm, test_acc, subtitle, cm_svg)
        print(f"  Saved figures -> {os.path.relpath(filt_svg, HERE)}, {os.path.relpath(cm_svg, HERE)}")


if __name__ == "__main__":
    main()
