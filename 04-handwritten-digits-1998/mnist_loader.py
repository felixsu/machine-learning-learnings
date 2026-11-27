"""
Read the MNIST dataset from its original IDX binary files into numpy arrays.

The IDX format (designed by Yann LeCun's team in the 1990s) has almost no
overhead: a tiny header of 32-bit big-endian integers followed by one raw
byte (0..255) per label or pixel.

  Labels file (IDX1):
    bytes  0..3  : magic number 2049  (0x00000801 = unsigned byte, 1 dimension)
    bytes  4..7  : number of labels   (60,000 for train, 10,000 for test)
    bytes  8..   : one byte per digit (0..9)

  Images file (IDX3):
    bytes  0..3  : magic number 2051  (0x00000803 = unsigned byte, 3 dimensions)
    bytes  4..7  : number of images   (60,000 for train, 10,000 for test)
    bytes  8..11 : rows               (28)
    bytes 12..15 : columns            (28)
    bytes 16..   : pixel brightnesses (0 = white background, 255 = dark ink),
                   stored row by row, top-left to bottom-right
"""

import gzip
import importlib.util
import os
import struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

FILES = {
    "train_images": "train-images-idx3-ubyte",
    "train_labels": "train-labels-idx1-ubyte",
    "test_images": "t10k-images-idx3-ubyte",
    "test_labels": "t10k-labels-idx1-ubyte",
}


def _read_bytes(path):
    """Read raw bytes from an unpacked IDX file, or from its .gz archive."""
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return f.read()
    gz_path = path + ".gz"
    if os.path.isfile(gz_path):
        with gzip.open(gz_path, "rb") as f:
            return f.read()
    raise FileNotFoundError(
        f"MNIST file not found: {path}\n"
        f"Run `python3 download_mnist.py` inside {HERE} first."
    )


def read_idx_images(path):
    """Return images as a float64 array of shape (N, 784) scaled to 0.0 .. 1.0."""
    raw = _read_bytes(path)
    magic, count, rows, cols = struct.unpack_from(">IIII", raw, 0)
    if magic != 2051:
        raise ValueError(f"{path}: expected IDX3 magic 2051, got {magic}")
    expected = 16 + count * rows * cols
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {len(raw)}")
    pixels = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return pixels.reshape(count, rows * cols).astype(np.float64) / 255.0


def read_idx_labels(path):
    """Return digit labels (0..9) as an int64 array of shape (N,)."""
    raw = _read_bytes(path)
    magic, count = struct.unpack_from(">II", raw, 0)
    if magic != 2049:
        raise ValueError(f"{path}: expected IDX1 magic 2049, got {magic}")
    expected = 8 + count
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)


def _has_mnist(data_dir):
    return all(
        os.path.isfile(os.path.join(data_dir, name))
        or os.path.isfile(os.path.join(data_dir, name + ".gz"))
        for name in FILES.values()
    )


def load_mnist(data_dir=None, auto_download=True):
    """Load ((X_train, y_train), (X_test, y_test)) from data_dir.

    X_train: (60000, 784) float64 in [0, 1]     y_train: (60000,) int64 in 0..9
    X_test : (10000, 784) float64 in [0, 1]     y_test : (10000,) int64 in 0..9
    """
    if data_dir is None:
        data_dir = os.path.join(HERE, "data")
    if not _has_mnist(data_dir) and auto_download:
        dl_path = os.path.join(HERE, "download_mnist.py")
        spec = importlib.util.spec_from_file_location("lesson_03_download_mnist", dl_path)
        dl_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dl_mod)
        dl_mod.ensure_mnist(data_dir)

    X_train = read_idx_images(os.path.join(data_dir, FILES["train_images"]))
    y_train = read_idx_labels(os.path.join(data_dir, FILES["train_labels"]))
    X_test = read_idx_images(os.path.join(data_dir, FILES["test_images"]))
    y_test = read_idx_labels(os.path.join(data_dir, FILES["test_labels"]))
    return (X_train, y_train), (X_test, y_test)


# ---------------------------------------------------------------------- #
# Terminal visualisations (no extra libraries needed)
# ---------------------------------------------------------------------- #
PIXEL_SHADES = " .:+*#@"


def ascii_digit(pixels, indent="    ", wide=True, crop=2):
    """Render a 784-pixel image (values in 0..1) as ASCII art.

    wide=True uses two characters per pixel so the 28x28 square looks square
    in a terminal font (where characters are roughly twice as tall as wide).
    crop trims the blank outer border (default 2 pixels on each side -> 24x24).
    """
    grid = np.asarray(pixels, dtype=np.float64).reshape(28, 28)
    lo, hi = crop, 28 - crop
    lines = []
    n_shades = len(PIXEL_SHADES)
    for r in range(lo, hi):
        chars = []
        for c in range(lo, hi):
            v = float(np.clip(grid[r, c], 0.0, 1.0))
            idx = min(n_shades - 1, int(v * n_shades))
            ch = PIXEL_SHADES[idx]
            chars.append(ch * 2 if wide else ch)
        lines.append(f"{indent}|{''.join(chars)}|")
    border = f"{indent}+{'-' * ((hi - lo) * (2 if wide else 1))}+"
    return "\n".join([border, *lines, border])


def ascii_weight_map(weights, indent="  ", crop=2):
    """Render a neuron's 784 weights as a 28x28 signed heatmap.

    '#' strong positive (ink here EXCITES the neuron)
    '+' mild positive
    ' ' near zero (neuron ignores this pixel)
    '-' mild negative
    '=' strong negative (ink here INHIBITS the neuron)
    """
    grid = np.asarray(weights, dtype=np.float64).reshape(28, 28)
    scale = float(np.percentile(np.abs(grid), 98)) or 1.0
    lo, hi = crop, 28 - crop
    lines = []
    for r in range(lo, hi):
        row = []
        for c in range(lo, hi):
            v = grid[r, c] / scale
            if v > 0.55:
                row.append("#")
            elif v > 0.20:
                row.append("+")
            elif v < -0.55:
                row.append("=")
            elif v < -0.20:
                row.append("-")
            else:
                row.append(" ")
        lines.append("".join(row))
    return lines


def center_digit(grid_28):
    """Normalise a 28x28 drawing the way NIST digits were normalised for MNIST:
    crop the ink bounding box, fit its longest side to 20 pixels, and place its
    centre of mass at the middle of the 28x28 frame (13.5, 13.5).
    """
    img = np.clip(np.asarray(grid_28, dtype=np.float64).reshape(28, 28), 0.0, 1.0)
    ys, xs = np.nonzero(img > 0.05)
    if len(ys) == 0:
        return img.reshape(784)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = img[y0:y1, x0:x1]
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, min(20, int(round(h * scale))))
    new_w = max(1, min(20, int(round(w * scale))))

    # Bilinear resize using pure numpy so we need no image library
    ry = np.linspace(0, h - 1, new_h)
    rx = np.linspace(0, w - 1, new_w)
    y_lo = np.floor(ry).astype(int)
    x_lo = np.floor(rx).astype(int)
    y_hi = np.minimum(y_lo + 1, h - 1)
    x_hi = np.minimum(x_lo + 1, w - 1)
    wy = (ry - y_lo)[:, None]
    wx = (rx - x_lo)[None, :]
    resized = (
        (1 - wy) * (1 - wx) * cropped[np.ix_(y_lo, x_lo)]
        + (1 - wy) * wx * cropped[np.ix_(y_lo, x_hi)]
        + wy * (1 - wx) * cropped[np.ix_(y_hi, x_lo)]
        + wy * wx * cropped[np.ix_(y_hi, x_hi)]
    )

    canvas = np.zeros((28, 28), dtype=np.float64)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized

    # Shift so the centre of mass sits near (13.5, 13.5)
    mass = float(canvas.sum())
    if mass > 0:
        grid_y, grid_x = np.indices((28, 28))
        cy = float((grid_y * canvas).sum() / mass)
        cx = float((grid_x * canvas).sum() / mass)
        dy = int(round(13.5 - cy))
        dx = int(round(13.5 - cx))
        shifted = np.zeros_like(canvas)
        sy0, sy1 = max(0, -dy), min(28, 28 - dy)
        sx0, sx1 = max(0, -dx), min(28, 28 - dx)
        shifted[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = canvas[sy0:sy1, sx0:sx1]
        canvas = shifted

    return canvas.reshape(784)
