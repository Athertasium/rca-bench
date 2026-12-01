"""One mock-llm server per app, loaded with only that app's replies.

The catch-all rules of different apps would shadow each other (first match wins), so
each app gets its own process. Between runs the injector replaces the fault list and
resets the server (call counters, ids, logs) through the admin API.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

from rca_faults.apps import child_env
from rca_faults.catalog import REPO_ROOT
from rca_mock_llm.config import Fault

START_TIMEOUT_S = 30.0


class MockError(RuntimeError):
    """The mock server did not start or rejected an admin call."""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(url: str, method: str = "GET", body: Any = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(  # noqa: S310 - local http URL built here
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
        raw = resp.read()
    return json.loads(raw) if raw else None


class MockLLM:
    """`with MockLLM(app, log_file) as mock:` starts the server; `mock.url` is its base URL."""

    def __init__(self, app: str, log_file: Path, mock_dir: Path | None = None) -> None:
        self.app = app
        self.mock_dir = mock_dir or REPO_ROOT / "apps" / app / "mock"
        self.log_file = log_file
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None

    def start(self) -> None:
        if not self.mock_dir.is_dir():
            raise MockError(f"no mock replies for {self.app}: {self.mock_dir}")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_file.open("wb")
        env = {
            **child_env(os.environ, {}, {}),  # sanitized like the apps' environment
            "MOCK_LLM_HOST": "127.0.0.1",
            "MOCK_LLM_PORT": str(self.port),
            "MOCK_LLM_CONFIG": str(self.mock_dir),
        }
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "rca_mock_llm.main"],
                env=env,
                stdout=self._log,
                stderr=subprocess.STDOUT,
            )
            self._wait_until_up(self._proc)
        except BaseException:  # incl. KeyboardInterrupt: never leave the server running
            self.stop()
            raise

    def _wait_until_up(self, proc: subprocess.Popen[bytes]) -> None:
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise MockError(f"mock-llm for {self.app} exited; see {self.log_file}")
            try:
                _request(f"{self.url}/v1/models")
                return
            except (OSError, urllib.error.URLError):
                time.sleep(0.2)
        raise MockError(f"mock-llm for {self.app} did not start; see {self.log_file}")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=10)
        if self._log is not None:
            self._log.close()
        self._proc, self._log = None, None

    def prepare(self, faults: Sequence[Fault]) -> None:
        """Install `faults` (replacing any) and reset counters before a run."""
        body = [f.model_dump(mode="json", exclude_none=True) for f in faults]
        try:
            _request(f"{self.url}/_admin/faults", "PUT", body)
            _request(f"{self.url}/_admin/reset", "POST")
        except (OSError, urllib.error.URLError) as err:
            raise MockError(f"mock-llm admin call failed for {self.app}: {err}") from err

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
