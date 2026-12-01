"""Background training jobs and persistent volume cache for Lesson 04+ demos.

Lessons 01–03 train in milliseconds, so their traces are computed inline.
From Lesson 04 onwards (60,000 MNIST images, CNNs, RNNs, Transformers), a run
can take several seconds. This module provides:

  1. A bounded worker pool so training runs in the background while the UI
     polls lightweight progress updates (epoch, mini-batch, live metrics).
  2. Deterministic persistent caching on `CACHE_DIR` (mounted as a Docker
     volume at `/cache`), stored safely as gzip-compressed UTF-8 JSON (never
     `pickle`), keyed by parameters + a SHA-256 fingerprint of the lesson code.
"""

from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import threading

logger = logging.getLogger(__name__)

JOB_ID_RE = re.compile(r"^[0-9a-f]{16}$")
MAX_CACHE_ENTRIES = 32
MAX_WORKERS = 2


def cache_root() -> Path:
    env = os.environ.get("CACHE_DIR")
    if env:
        return Path(env).resolve()
    return (Path(__file__).resolve().parents[1] / ".cache").resolve()


class JobNotFound(Exception):
    pass


class JobNotReady(Exception):
    pass


class JobFailed(Exception):
    pass


def _traces_dir() -> Path:
    d = (cache_root() / "traces").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _trace_file(job_id: str) -> Path:
    if not JOB_ID_RE.fullmatch(job_id):
        raise JobNotFound(f"unknown job {job_id!r}")
    root = _traces_dir()
    path = (root / f"{job_id}.json.gz").resolve()
    if not path.is_relative_to(root):
        raise JobNotFound(f"unknown job {job_id!r}")
    return path


def _code_fingerprint(demo_module) -> str:
    h = hashlib.sha256()
    demo_file = getattr(demo_module, "__file__", None)
    if demo_file and os.path.isfile(demo_file):
        h.update(Path(demo_file).read_bytes())
    extra_files = getattr(demo_module, "FINGERPRINT_FILES", None)
    if callable(extra_files):
        for p in extra_files():
            if os.path.isfile(p):
                h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def compute_job_id(demo_key: str, demo_module, params_json: str) -> str:
    fp = _code_fingerprint(demo_module)
    payload = f"{demo_key}:{fp}:{params_json}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _prune_cache():
    root = _traces_dir()
    files = sorted(root.glob("*.json.gz"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[MAX_CACHE_ENTRIES:]:
        try:
            stale.unlink()
        except OSError:
            pass


class JobManager:
    def __init__(self, max_workers: int = MAX_WORKERS):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ml-demo")
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def is_cached(self, demo_key: str, demo_module, params) -> bool:
        """True if this exact run is already in the persistent cache."""
        return _trace_file(compute_job_id(demo_key, demo_module, params.model_dump_json())).is_file()

    def submit(self, demo_key: str, demo_module, params) -> dict:
        params_json = params.model_dump_json()
        job_id = compute_job_id(demo_key, demo_module, params_json)
        path = _trace_file(job_id)
        total_epochs = int(getattr(params, "epochs", 0) or 0)

        if path.is_file():
            try:
                path.touch()
            except OSError:
                pass
            done_state = {
                "jobId": job_id,
                "status": "done",
                "phase": "done",
                "epoch": total_epochs,
                "totalEpochs": total_epochs,
                "batch": 0,
                "totalBatches": 0,
                "progress": 1.0,
                "message": "Loaded from persistent cache",
                "cached": True,
                "error": None,
            }
            with self._lock:
                self._jobs[job_id] = done_state
            return dict(done_state)

        with self._lock:
            existing = self._jobs.get(job_id)
            if existing and existing["status"] in ("queued", "running"):
                return dict(existing)

            state = {
                "jobId": job_id,
                "status": "queued",
                "phase": "starting",
                "epoch": 0,
                "totalEpochs": total_epochs,
                "batch": 0,
                "totalBatches": 0,
                "progress": 0.0,
                "message": "Queued training job…",
                "cached": False,
                "error": None,
            }
            self._jobs[job_id] = state

        self._pool.submit(self._run, job_id, demo_module, params, path)
        return dict(state)

    def _run(self, job_id: str, demo_module, params, path: Path):
        def update(**fields):
            with self._lock:
                cur = self._jobs.get(job_id)
                if cur is not None:
                    cur.update(fields)

        update(status="running", phase="starting", message="Preparing dataset…")
        try:
            sig = inspect.signature(demo_module.trace)
            if "progress_cb" in sig.parameters:
                result = demo_module.trace(params, progress_cb=update)
            else:
                result = demo_module.trace(params)

            raw_json = json.dumps(result, separators=(",", ":")).encode("utf-8")
            compressed = gzip.compress(raw_json, compresslevel=6)
            tmp_path = path.with_name(f"{job_id}.{threading.get_ident()}.tmp")
            tmp_path.write_bytes(compressed)
            os.replace(tmp_path, path)
            _prune_cache()

            total_epochs = int(getattr(params, "epochs", 0) or 0)
            update(
                status="done",
                phase="done",
                epoch=total_epochs,
                progress=1.0,
                message="Training complete",
                error=None,
            )
        except ValueError as exc:
            update(status="failed", phase="failed", error=str(exc), message="Invalid parameters")
        except Exception:
            logger.exception("Background training job %s failed", job_id)
            update(
                status="failed",
                phase="failed",
                error="Training job failed unexpectedly. Check server logs for details.",
                message="Training failed",
            )

    def status(self, job_id: str) -> dict:
        path = _trace_file(job_id)
        with self._lock:
            mem = self._jobs.get(job_id)
            if mem is not None:
                return dict(mem)
        if path.is_file():
            return {
                "jobId": job_id,
                "status": "done",
                "phase": "done",
                "epoch": 0,
                "totalEpochs": 0,
                "batch": 0,
                "totalBatches": 0,
                "progress": 1.0,
                "message": "Loaded from persistent cache",
                "cached": True,
                "error": None,
            }
        raise JobNotFound(f"job {job_id!r} not found")

    def read_gzipped(self, job_id: str) -> bytes:
        st = self.status(job_id)
        if st["status"] in ("queued", "running"):
            raise JobNotReady("training job is still running")
        if st["status"] == "failed":
            raise JobFailed(st.get("error") or "training job failed")
        path = _trace_file(job_id)
        if not path.is_file():
            raise JobNotFound(f"cached result for {job_id!r} not found")
        return path.read_bytes()

    def read_json_bytes(self, job_id: str) -> bytes:
        return gzip.decompress(self.read_gzipped(job_id))


jobs = JobManager()
