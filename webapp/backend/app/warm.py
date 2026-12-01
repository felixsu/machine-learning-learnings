"""Train the public site's runs in advance (see public.py).

    docker compose exec backend python -m app.warm

Runs one job at a time and skips runs that are already cached, so it is safe
to run again after every deploy: only runs whose lesson code changed are
trained again. Takes a few minutes on a small server.
"""

from __future__ import annotations

import sys
import time

from .jobs import jobs
from .main import DEMOS
from .public import PRETRAINED


def main() -> int:
    failed = 0
    for demo_key, runs in PRETRAINED.items():
        demo = DEMOS[demo_key]
        for label, body in runs:
            params = demo.Params.model_validate(body)
            start = time.monotonic()
            status = jobs.submit(demo_key, demo, params)
            while status["status"] in ("queued", "running"):
                time.sleep(1)
                status = jobs.status(status["jobId"])
            took = time.monotonic() - start
            how = "cached" if status.get("cached") else f"trained in {took:.0f} s"
            print(f"{demo_key:<12} {label:<45} {status['status']:<7} {how}", flush=True)
            if status["status"] != "done":
                print(f"  error: {status.get('error')}", flush=True)
                failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
