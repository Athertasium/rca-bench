"""End-to-end fault injection (step 3.4 done-when).

    uv run python smoke/run_inject.py                      # one fault per app
    uv run python smoke/run_inject.py --all --repeats 2    # the whole catalog, twice
    uv run python smoke/run_inject.py FAULT_ID ...         # chosen faults

Needs `docker compose up -d` and `npm ci --prefix apps/notes-pipeline`. Same isolation
as the other smoke tests (throwaway database, unique Redis stream, free ports): starts
the collector, worker and query API as real processes, builds the fixture repo in a
temporary directory OUTSIDE this repo ($RCA_FIXTURE_DIR, as a benchmark should), then
runs the real `rca-faults inject` CLI. It exits 0 only if every run of every fault is
valid; ground_truth.json and the mock-llm logs are kept in .smoke-logs/<run>/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import redis
from run_apps import as_url
from run_smoke import REDIS_URL, ROOT, services, throwaway_db

DEFAULT_FAULTS = ("rag-search-order-flipped", "tool-orders-lookup-column", "notes-webhook-outage")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fault_ids", nargs="*")
    parser.add_argument("--all", action="store_true", help="every fault in the catalog")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    fault_ids = [] if args.all else (args.fault_ids or list(DEFAULT_FAULTS))
    run_id = uuid.uuid4().hex[:8]
    stream = f"rca:inject:{run_id}"
    logs = ROOT / ".smoke-logs" / f"inject-{run_id}"
    logs.mkdir(parents=True, exist_ok=True)
    fixture_dir = Path(tempfile.mkdtemp(prefix="rca-fixture-"))
    rds = redis.Redis.from_url(REDIS_URL)
    started = time.monotonic()
    cli = [sys.executable, "-m", "rca_faults.cli"]
    try:
        with throwaway_db() as dsn, services(dsn, stream, logs) as svc:
            env = {**os.environ, "RCA_FIXTURE_DIR": str(fixture_dir), "PYTHONUNBUFFERED": "1"}
            build = subprocess.run(  # noqa: S603 - fixed argv
                [*cli, "fixture", "build"], env=env, cwd=ROOT, check=False
            )
            if build.returncode:
                print("INJECT SMOKE FAILED: fixture build", file=sys.stderr)
                return 1
            inject = subprocess.run(  # noqa: S603 - fixed argv
                [
                    *cli,
                    "inject",
                    *fault_ids,
                    "--repeats",
                    str(args.repeats),
                    "--out",
                    str(logs),
                    "--collector",
                    svc.collector_url,
                    "--query",
                    svc.query_url,
                    "--database-url",
                    as_url(dsn),
                    "--redis-url",
                    REDIS_URL,
                    "--stream",
                    stream,
                ],
                env=env,
                cwd=ROOT,
                check=False,
            )
            dead = rds.xlen(f"{stream}:dead")
    finally:
        rds.delete(stream, f"{stream}:dead")
        rds.close()
        shutil.rmtree(fixture_dir, onexc=lambda f, p, e: (os.chmod(p, 0o700), f(p)))
    summary = json.loads((logs / "ground_truth.json").read_text())["summary"]
    elapsed = time.monotonic() - started
    if inject.returncode or dead or summary["invalid_faults"]:
        print(f"INJECT SMOKE FAILED ({dead} dead-lettered): {summary}\n  {logs}", file=sys.stderr)
        return 1
    print(f"INJECT SMOKE PASSED: {summary['runs']} runs of {summary['faults']} faults "
          f"in {elapsed:.0f}s; {logs / 'ground_truth.json'}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
