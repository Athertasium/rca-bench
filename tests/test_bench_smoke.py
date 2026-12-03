"""Runs smoke/run_bench.py: the benchmark harness end to end with scripted agents."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.integration


def test_benchmark_harness_end_to_end() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (ROOT / "apps" / "notes-pipeline" / "node_modules" / "@opentelemetry").is_dir():
        pytest.skip("run `npm ci --prefix apps/notes-pipeline` first")
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(ROOT / "smoke" / "run_bench.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if "Postgres" in proc.stderr and "connection" in proc.stderr.lower():
        pytest.skip("Postgres not reachable; run `docker compose up -d`")
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "BENCH SMOKE PASSED" in proc.stdout
