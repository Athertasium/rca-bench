"""Runs the notes-pipeline (TypeScript) checks: prettier + tsc, then its node:test suite.

The suite starts the real mock-llm from this venv and uses a throwaway Postgres DB.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "apps" / "notes-pipeline"

pytestmark = pytest.mark.integration


def _npm(*args: str) -> subprocess.CompletedProcess[str]:
    npm = shutil.which("npm")
    assert npm is not None
    return subprocess.run(  # noqa: S603 - fixed argv
        [npm, "run", *args],
        cwd=APP,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


@pytest.fixture(scope="module", autouse=True)
def _node_ready() -> None:
    if shutil.which("node") is None or shutil.which("npm") is None:
        pytest.skip("node/npm not on PATH")
    if not (APP / "node_modules" / "@opentelemetry").is_dir():
        pytest.skip("run `npm ci --prefix apps/notes-pipeline` first")


def test_lint_and_typecheck() -> None:
    proc = _npm("lint")
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


def test_node_suite() -> None:
    proc = _npm("test:tap")
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "# fail 0" in proc.stdout
    assert "# skipped 0" in proc.stdout, "suite skipped tests (no venv or Postgres?)"
