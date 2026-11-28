"""
Download and clean Lewis Carroll's *Alice's Adventures in Wonderland* (1865).

Project Gutenberg eBook #11 is in the public domain worldwide. This script
fetches the UTF-8 text over HTTPS (with a strict byte cap), strips the
Project Gutenberg license header and footer, normalises typographic quotes and
dashes into plain printable ASCII, verifies the cleaned SHA-256 checksum, and
saves `data/alice.txt` (~148 KB).

Because `data/alice.txt` is committed directly to the repository, normal runs
of Lesson 06a, Lesson 06b, Lesson 06c, and the Docker web app work completely
offline without touching the network.

Usage:
    python3 download_alice.py
    python3 download_alice.py --force
"""

import argparse
import hashlib
import os
import re
import ssl
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "data", "alice.txt")

GUTENBERG_URLS = (
    "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11.txt",
    "https://gist.githubusercontent.com/phillipj/4944029/raw/75ba2243dd5ec2875f629bf5d79f6c1e4b5a8b46/alice_in_wonderland.txt",
    "https://www.gutenberg.org/cache/epub/11/pg11.txt",
)
MAX_DOWNLOAD_BYTES = 2_000_000  # hard 2 MB safety cap (~175 KB expected)

# Exact SHA-256 of canonical cleaned `data/alice.txt` (144,470 bytes, 71 ASCII chars).
EXPECTED_CLEAN_SHA256: str | None = "23ee319f4e640ad802a7483fc0f57409c00c6bd701d3a472cc0c8f38e67905cd"

PUNCT_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2014": "--",
    "\u2013": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\ufeff": "",
})


def clean_gutenberg_alice(raw_text: str) -> str:
    """Strip Gutenberg framing and normalise punctuation to clean ASCII."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").translate(PUNCT_MAP)

    start_match = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    if start_match:
        text = text[start_match.end():]

    end_match = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    if end_match:
        text = text[:end_match.start()]

    # Remove illustration bracket tags like `[Illustration]` that interrupt prose flow
    text = re.sub(r"\[Illustration[^\]]*\]", "", text)

    # Keep printable ASCII + newlines only, trim trailing spaces per line
    cleaned_lines = []
    for line in text.split("\n"):
        ascii_line = "".join(ch for ch in line if ch == "\n" or (32 <= ord(ch) <= 126))
        cleaned_lines.append(ascii_line.rstrip())

    body = "\n".join(cleaned_lines).strip()
    body = re.sub(r"\n{3,}", "\n\n", body) + "\n"
    if len(body) < 100_000 or "Alice" not in body or "Rabbit" not in body:
        raise ValueError("Downloaded text did not look like Alice's Adventures in Wonderland.")
    return body


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verified_ssl_context() -> ssl.SSLContext:
    """Build a strict TLS context, using certifi or macOS /etc/ssl/cert.pem if needed."""
    ctx = ssl.create_default_context()
    if ctx.cert_store_stats()["x509_ca"] == 0:
        try:
            import certifi  # type: ignore
            ctx.load_verify_locations(cafile=certifi.where())
        except ImportError:
            if os.path.isfile("/etc/ssl/cert.pem"):
                ctx.load_verify_locations(cafile="/etc/ssl/cert.pem")
    return ctx


def _fetch_https(url: str) -> str:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS download URL: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "ml-history-lessons/1.0 (educational)"})
    with urllib.request.urlopen(req, timeout=20, context=_verified_ssl_context()) as resp:  # nosec B310
        raw = resp.read(MAX_DOWNLOAD_BYTES + 1)
    if len(raw) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Download exceeded {MAX_DOWNLOAD_BYTES:,} byte safety cap.")
    return raw.decode("utf-8", errors="replace")


def ensure_alice(out_path: str = DEFAULT_OUT, force: bool = False, quiet: bool = False) -> str:
    """Return path to `alice.txt`, downloading only if missing or `force=True`."""
    if os.path.isfile(out_path) and not force:
        existing = open(out_path, "rb").read()
        digest = sha256_bytes(existing)
        if EXPECTED_CLEAN_SHA256 and digest != EXPECTED_CLEAN_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for {out_path}: got {digest}, expected {EXPECTED_CLEAN_SHA256}"
            )
        if not quiet:
            print(f"Found {out_path} ({len(existing):,} bytes, sha256={digest[:12]}...)")
        return out_path

    last_err: Exception | None = None
    raw_text: str | None = None
    for url in GUTENBERG_URLS:
        try:
            if not quiet:
                print(f"Fetching {url} ...")
            raw_text = _fetch_https(url)
            break
        except Exception as exc:
            last_err = exc

    if raw_text is None:
        raise RuntimeError(f"Could not download Alice in Wonderland: {last_err}")

    cleaned = clean_gutenberg_alice(raw_text)
    encoded = cleaned.encode("utf-8")
    digest = sha256_bytes(encoded)
    if EXPECTED_CLEAN_SHA256 and digest != EXPECTED_CLEAN_SHA256:
        raise ValueError(
            f"Cleaned Alice text SHA-256 {digest} != expected {EXPECTED_CLEAN_SHA256}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(encoded)
    os.replace(tmp_path, out_path)

    if not quiet:
        vocab = sorted(set(cleaned))
        print(
            f"Saved {out_path}: {len(encoded):,} bytes, {len(cleaned):,} chars, "
            f"{len(vocab)} unique chars, sha256={digest}"
        )
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Download and clean Alice's Adventures in Wonderland.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output file path (default: data/alice.txt)")
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists")
    args = parser.parse_args()
    ensure_alice(args.out, force=args.force, quiet=False)


if __name__ == "__main__":
    main()
