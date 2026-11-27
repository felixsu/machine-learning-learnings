"""
Shared MNIST loader and 2D image helpers for Lesson 05 (Convolutional Networks).

Instead of downloading a second copy of MNIST, this module reuses Lesson 04's
`mnist_loader.py` and points at `../04-handwritten-digits-1998/data` by default
(auto-downloading into that folder if it isn't there yet).

The key difference from Lesson 04:
  - Lesson 04 flattened each 28x28 image into a 1D row of 784 numbers.
  - Lesson 05 keeps the 2D grid intact: shape (N, 1, 28, 28) —
    (batch, channels=1, height=28, width=28) — so 5x5 filters can slide across
    neighbouring pixels.
"""

import importlib.util
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LESSON_04_DIR = os.path.normpath(os.path.join(HERE, "..", "04-handwritten-digits-1998"))
DEFAULT_DATA_DIR = os.path.join(LESSON_04_DIR, "data")

_LESSON_04_CACHE = {}


def _load_lesson04_module(filename):
    """Import a Python file from Lesson 04 without mutating sys.path."""
    if filename not in _LESSON_04_CACHE:
        path = os.path.join(LESSON_04_DIR, filename)
        mod_name = f"lesson_04_{filename[:-3]}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _LESSON_04_CACHE[filename] = mod
    return _LESSON_04_CACHE[filename]


def load_mnist_images(data_dir=None, auto_download=True):
    """Load MNIST as 4D image tensors ((X_train, y_train), (X_test, y_test)).

    X_train: (60000, 1, 28, 28) float64 in [0, 1]   y_train: (60000,) int64
    X_test : (10000, 1, 28, 28) float64 in [0, 1]   y_test : (10000,) int64
    """
    loader = _load_lesson04_module("mnist_loader.py")
    target_dir = DEFAULT_DATA_DIR if data_dir is None else data_dir
    (X_train_flat, y_train), (X_test_flat, y_test) = loader.load_mnist(
        data_dir=target_dir, auto_download=auto_download
    )
    X_train = X_train_flat.reshape(-1, 1, 28, 28)
    X_test = X_test_flat.reshape(-1, 1, 28, 28)
    return (X_train, y_train), (X_test, y_test)


def load_lesson04_network_module():
    """Return Lesson 04's `network.py` module for apples-to-apples MLP comparison."""
    return _load_lesson04_module("network.py")


def load_lesson04_loader_module():
    """Return Lesson 04's `mnist_loader.py` module (ascii_digit, center_digit)."""
    return _load_lesson04_module("mnist_loader.py")


def shift_images(X, dx=0, dy=0):
    """Translate a batch of 28x28 images by (dx columns, dy rows) with zero fill.

    Positive dx shifts right; positive dy shifts down.
    Accepts shape (N, 1, 28, 28), (N, 28, 28), (N, 784), or a single (28, 28)/(784,).
    Returns an array with the same shape as X.
    """
    arr = np.asarray(X, dtype=np.float64)
    orig_shape = arr.shape
    if dx == 0 and dy == 0:
        return arr.copy()

    if arr.ndim == 1 and arr.size == 784:
        imgs = arr.reshape(1, 28, 28)
    elif arr.ndim == 2 and arr.shape == (28, 28):
        imgs = arr.reshape(1, 28, 28)
    elif arr.ndim == 2 and arr.shape[1] == 784:
        imgs = arr.reshape(-1, 28, 28)
    elif arr.ndim == 3:
        imgs = arr
    elif arr.ndim == 4 and arr.shape[1] == 1:
        imgs = arr[:, 0, :, :]
    else:
        raise ValueError(f"Unsupported image shape for shift_images: {orig_shape}")

    _, h, w = imgs.shape
    out = np.zeros_like(imgs)

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)

    if src_y0 < src_y1 and src_x0 < src_x1:
        out[:, src_y0 + dy:src_y1 + dy, src_x0 + dx:src_x1 + dx] = (
            imgs[:, src_y0:src_y1, src_x0:src_x1]
        )

    return out.reshape(orig_shape)


# ---------------------------------------------------------------------- #
# Terminal visualisations for 5x5 filters and 2D feature maps
# ---------------------------------------------------------------------- #
PIXEL_SHADES = " .:+*#@"


def ascii_digit(image, indent="    ", wide=True, crop=2):
    """Render a 28x28 image (any shape with 784 elements) as ASCII art."""
    loader = load_lesson04_loader_module()
    return loader.ascii_digit(np.asarray(image).reshape(784), indent=indent, wide=wide, crop=crop)


def ascii_filter(kernel, scale=None):
    """Render a small signed 2D filter (e.g. 5x5) as ASCII heatmap lines.

    '#' strong positive   '+' mild positive   '.' near zero
    '-' mild negative     '=' strong negative
    """
    grid = np.asarray(kernel, dtype=np.float64)
    if scale is None:
        scale = float(np.max(np.abs(grid))) or 1.0
    lines = []
    for r in range(grid.shape[0]):
        cells = []
        for c in range(grid.shape[1]):
            v = grid[r, c] / scale
            if v > 0.55:
                ch = "##"
            elif v > 0.20:
                ch = "++"
            elif v < -0.55:
                ch = "=="
            elif v < -0.20:
                ch = "--"
            else:
                ch = ".."
            cells.append(ch)
        lines.append(" ".join(cells))
    return lines


def ascii_feature_map(fmap, wide=True):
    """Render a non-negative 2D feature map (e.g. after ReLU) as ASCII lines."""
    grid = np.asarray(fmap, dtype=np.float64)
    hi = float(np.max(grid))
    if hi <= 1e-12:
        hi = 1.0
    n_shades = len(PIXEL_SHADES)
    lines = []
    for r in range(grid.shape[0]):
        row = []
        for c in range(grid.shape[1]):
            v = float(np.clip(grid[r, c] / hi, 0.0, 1.0))
            idx = min(n_shades - 1, int(v * n_shades))
            ch = PIXEL_SHADES[idx]
            row.append(ch * 2 if wide else ch)
        lines.append("".join(row))
    return lines
