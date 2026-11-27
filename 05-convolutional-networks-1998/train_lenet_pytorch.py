"""
Optional Comparison: Full LeNet-5 in PyTorch (automatic backpropagation).

In `cnn.py` we wrote every line of `conv2d_backward` and `maxpool2d_backward`
by hand in pure NumPy so nothing is hidden. This optional script shows how
PyTorch implements the exact same idea in ~25 lines using **autograd**:
calling `loss.backward()` automatically computes the exact same gradients we
derived by hand, while running on optimised C++/SIMD kernels across all 60,000
MNIST training digits in seconds.

Requires PyTorch (not needed for the rest of Lesson 05 or the web app):
    pip install torch

Run:
    python3 train_lenet_pytorch.py                # classic LeNet-5 (44,426 params) on 60,000 MNIST
    python3 train_lenet_pytorch.py --arch tiny    # exact TinyLeNet (5,142 params) in PyTorch
"""

import argparse
import sys
import time
import numpy as np

from mnist_data import load_mnist_images, shift_images

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print(
        "PyTorch is not installed in this environment.\n"
        "This script is an optional comparison — all core Lesson 05 scripts\n"
        "(`hand_filters.py`, `train_cnn.py`, `inspect_maps.py`, `shift_test.py`)\n"
        "run with NumPy alone.\n\n"
        "To try PyTorch LeNet-5, install PyTorch in your virtual environment:\n"
        "    pip install torch\n"
    )
    sys.exit(0)


class LeNet5(nn.Module):
    """LeCun et al. (1998) LeNet-5 adapted to 28x28 MNIST + ReLU + MaxPool.

    Input (1, 28, 28)
      -> Conv1 (1 -> 6, 5x5) + ReLU -> MaxPool 2x2  -> (6, 12, 12)
      -> Conv2 (6 -> 16, 5x5) + ReLU -> MaxPool 2x2 -> (16, 4, 4)
      -> Flatten (256) -> FC 120 + ReLU -> FC 84 + ReLU -> FC 10
    Total: 44,426 parameters.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class PyTorchTinyLeNet(nn.Module):
    """Exact PyTorch twin of `cnn.py`'s TinyLeNet (5,142 parameters)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc = nn.Linear(16 * 4 * 4, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc(x.view(x.size(0), -1))


def evaluate(model, X_t, y_t, batch_size=512):
    model.eval()
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            xb = X_t[i:i + batch_size]
            yb = y_t[i:i + batch_size]
            logits = model(xb)
            total_loss += float(F.cross_entropy(logits, yb, reduction="sum"))
            correct += int((logits.argmax(dim=1) == yb).sum())
    return total_loss / len(X_t), correct / len(X_t)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", choices=("lenet5", "tiny"), default="lenet5",
                        help="lenet5 (44,426 params) or tiny (5,142 params matching cnn.py)")
    parser.add_argument("--epochs", type=int, default=10, help="training epochs (default: 10)")
    parser.add_argument("--lr", type=float, default=0.05, help="SGD learning rate (default: 0.05)")
    parser.add_argument("--batch-size", type=int, default=64, help="mini-batch size (default: 64)")
    parser.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    (X_train_np, y_train_np), (X_test_np, y_test_np) = load_mnist_images()
    X_train = torch.from_numpy(X_train_np.astype(np.float32))
    y_train = torch.from_numpy(y_train_np.astype(np.int64))
    X_test = torch.from_numpy(X_test_np.astype(np.float32))
    y_test = torch.from_numpy(y_test_np.astype(np.int64))

    model = LeNet5() if args.arch == "lenet5" else PyTorchTinyLeNet()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    print("=" * 74)
    print(f" PyTorch Comparison: {args.arch} ({n_params:,} params) on 60,000 MNIST")
    print("=" * 74)
    print("    epoch | train loss | test loss | test acc | elapsed")
    print("    ------+------------+-----------+----------+--------")

    t0 = time.perf_counter()
    n = len(X_train)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        running_loss = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = X_train[idx], y_train[idx]
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()   # <-- automates conv2d_backward + maxpool2d_backward!
            opt.step()
            running_loss += float(loss) * len(idx)

        te_loss, te_acc = evaluate(model, X_test, y_test)
        elapsed = time.perf_counter() - t0
        print(f"    {epoch:5d} |   {running_loss / n:8.4f} |  {te_loss:8.4f} |  {te_acc:6.2%}  | {elapsed:5.1f}s")

    # Quick ±3 px shift check
    for dx in (-3, 0, 3):
        xs = torch.from_numpy(shift_images(X_test_np, dx=dx).astype(np.float32))
        _, acc = evaluate(model, xs, y_test)
        print(f"  Shift dx={dx:+d} px -> test accuracy {acc:.2%}")


if __name__ == "__main__":
    main()
