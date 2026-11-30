"""Runs smoke/run_smoke.py: real OTel Python + JS SDKs -> collector -> worker -> query API."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.integration


def test_real_sdks_end_to_end() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (ROOT / "smoke" / "js" / "node_modules" / "@opentelemetry").is_dir():
        pytest.skip("run `npm ci --prefix smoke/js` first")
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(ROOT / "smoke" / "run_smoke.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if "Postgres" in proc.stderr and "connection" in proc.stderr.lower():
        pytest.skip("Postgres not reachable; run `docker compose up -d`")
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "SMOKE PASSED" in proc.stdout
