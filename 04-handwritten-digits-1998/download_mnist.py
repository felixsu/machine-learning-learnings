"""
Download and verify the MNIST dataset (60,000 training + 10,000 test digits).

MNIST was published in 1998 by Yann LeCun, Corinna Cortes and Christopher
Burges. Each file is gzip-compressed IDX binary data (~11 MB in total).

This script tries two reliable HTTPS mirrors (Google Cloud Storage and
PyTorch's AWS S3 bucket), checks the exact byte size and SHA-256 checksum of
every file before unpacking, and writes the unpacked IDX files into `data/`.

Run:
    python3 download_mnist.py
    python3 download_mnist.py --force
"""

import argparse
import gzip
import hashlib
import os
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]

# (filename_without_gz, gz_bytes, gz_sha256, raw_bytes, raw_sha256)
ARCHIVES = [
    (
        "train-images-idx3-ubyte",
        9_912_422,
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        47_040_016,
        "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    ),
    (
        "train-labels-idx1-ubyte",
        28_881,
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        60_008,
        "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    ),
    (
        "t10k-images-idx3-ubyte",
        1_648_877,
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        7_840_016,
        "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    ),
    (
        "t10k-labels-idx1-ubyte",
        4_542,
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        10_008,
        "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
    ),
]


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(262_144)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_checked(gz_name, expected_bytes, expected_sha256):
    """Fetch gz_name over HTTPS with a strict byte cap and SHA-256 check."""
    last_err = None
    for base in MIRRORS:
        url = base + gz_name
        if not url.startswith("https://"):
            raise ValueError(f"Refusing non-HTTPS URL: {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ml-history-lesson-03/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                buf = bytearray()
                while True:
                    chunk = resp.read(262_144)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > expected_bytes + 1024:
                        raise ValueError(f"{url}: response exceeded expected size {expected_bytes}")
            data = bytes(buf)
            if len(data) != expected_bytes:
                raise ValueError(f"{url}: expected {expected_bytes} bytes, got {len(data)}")
            digest = _sha256_bytes(data)
            if digest != expected_sha256:
                raise ValueError(f"{url}: SHA-256 mismatch ({digest} != {expected_sha256})")
            return data, base
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_err = exc
    raise RuntimeError(f"Could not download {gz_name} from any mirror: {last_err}")


def ensure_mnist(data_dir=None, force=False, quiet=False, on_file=None):
    """Ensure all 4 unpacked, checksum-verified MNIST files exist in data_dir."""
    if data_dir is None:
        data_dir = os.path.join(HERE, "data")
    os.makedirs(data_dir, exist_ok=True)

    for idx, (raw_name, gz_size, gz_sha, raw_size, raw_sha) in enumerate(ARCHIVES, start=1):
        raw_path = os.path.join(data_dir, raw_name)
        gz_path = raw_path + ".gz"
        if on_file:
            on_file(idx, len(ARCHIVES), raw_name)

        if not force and os.path.isfile(raw_path) and os.path.getsize(raw_path) == raw_size:
            if _sha256_file(raw_path) == raw_sha:
                if not quiet:
                    print(f"  [ok] {raw_name:<26s} ({raw_size:>10,d} bytes, verified)")
                continue

        # Reuse local .gz if already present and valid; otherwise download it.
        gz_bytes = None
        if not force and os.path.isfile(gz_path) and os.path.getsize(gz_path) == gz_size:
            candidate = open(gz_path, "rb").read()
            if _sha256_bytes(candidate) == gz_sha:
                gz_bytes = candidate
                source = "local .gz"

        if gz_bytes is None:
            if not quiet:
                print(f"  [..] downloading {raw_name}.gz ({gz_size / 1e6:.2f} MB)...")
            gz_bytes, source = _download_checked(raw_name + ".gz", gz_size, gz_sha)
            tmp_gz = gz_path + ".tmp"
            with open(tmp_gz, "wb") as f:
                f.write(gz_bytes)
            os.replace(tmp_gz, gz_path)

        raw_bytes = gzip.decompress(gz_bytes)
        if len(raw_bytes) != raw_size or _sha256_bytes(raw_bytes) != raw_sha:
            raise RuntimeError(f"{raw_name}: unpacked data failed size/SHA-256 verification")

        tmp_raw = raw_path + ".tmp"
        with open(tmp_raw, "wb") as f:
            f.write(raw_bytes)
        os.replace(tmp_raw, raw_path)
        if not quiet:
            print(f"  [ok] {raw_name:<26s} ({raw_size:>10,d} bytes, from {source})")

    return data_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "data"),
                        help="directory to store the MNIST files")
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = parser.parse_args()

    print("=" * 68)
    print(" MNIST Dataset Downloader (60,000 train + 10,000 test digits)")
    print("=" * 68)
    ensure_mnist(args.data_dir, force=args.force)
    print("\n Ready! Next try:  python3 train_baseline.py   or   python3 train_digits.py\n")


if __name__ == "__main__":
    main()
