"""The services a run needs, as real processes on free local ports.

The virtualenv's python is started directly: terminating a `uv run` wrapper would orphan
the server on Windows.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from rca_bench.errors import BenchError

_START_TIMEOUT_S = 30.0
COLLECTOR = "rca_collector.main"
WORKER = "rca_collector.worker.main"
QUERY = "rca_collector.query.main"

# settings of the LLM: they reach the investigating agent only, never a service
_LLM_PREFIXES = ("LLM_", "ANTHROPIC_", "OPENROUTER_", "NVIDIA_", "OPENAI_", "GROQ_")
# settings of the harness, the apps and the stores: the agent gets none of them
_HARNESS_PREFIXES = (
    *("RCA_", "RAG_", "TOOL_AGENT_", "NOTES_", "DEPLOYMENT_", "MOCK_LLM_", "USE_MOCK_LLM"),
    *("GITHUB_", "DATABASE_URL", "REDIS_URL", "PG", "OTEL_", "OTLP_", "COLLECTOR_", "QUERY_"),
)


def _without(env: Mapping[str, str], prefixes: tuple[str, ...]) -> dict[str, str]:
    kept = {k: v for k, v in env.items() if not k.upper().startswith(prefixes)}
    return kept | {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}


def service_env(env: Mapping[str, str]) -> dict[str, str]:
    return _without(env, (*_LLM_PREFIXES, "GITHUB_"))


def agent_env(env: Mapping[str, str]) -> dict[str, str]:
    return _without(env, _HARNESS_PREFIXES)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/healthz", timeout=2) as resp:  # noqa: S310 - local
            return bool(json.loads(resp.read()))
    except (OSError, ValueError):
        return False


def _wait_healthy(proc: subprocess.Popen[bytes], module: str, url: str, log: Path) -> None:
    deadline = time.monotonic() + _START_TIMEOUT_S
    while not _healthy(url):
        if proc.poll() is not None:
            raise BenchError(f"{module} exited with {proc.returncode}; see {log}")
        if time.monotonic() > deadline:
            raise BenchError(f"{module} not healthy after {_START_TIMEOUT_S:.0f} s; see {log}")
        time.sleep(0.2)


@contextmanager
def process(module: str, env: Mapping[str, str], log: Path, url: str | None) -> Iterator[None]:
    """`python -m module`, stopped on exit; with `url`, waits until it is healthy."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out:
        proc = subprocess.Popen(  # noqa: S603 - fixed argv
            [sys.executable, "-m", module], env=dict(env), stdout=out, stderr=subprocess.STDOUT
        )
        try:
            if url is not None:
                _wait_healthy(proc, module, url, log)
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@contextmanager
def query_api(env: Mapping[str, str], dsn: str, log: Path) -> Iterator[str]:
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    full = {**env, "DATABASE_URL": dsn, "QUERY_HOST": "127.0.0.1", "QUERY_PORT": str(port)}
    with process(QUERY, full, log, url):
        yield url


@contextmanager
def ingest(
    env: Mapping[str, str], dsn: str, redis_url: str, stream: str, logs: Path
) -> Iterator[str]:
    """Collector + worker; yields the OTLP endpoint."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    full = {
        **env,
        "DATABASE_URL": dsn,
        "REDIS_URL": redis_url,
        "OTLP_STREAM": stream,
        "COLLECTOR_HOST": "127.0.0.1",
        "COLLECTOR_PORT": str(port),
        "WORKER_NAME": "bench-worker",
    }
    with (
        process(COLLECTOR, full, logs / "collector.log", url),
        process(WORKER, full, logs / "worker.log", None),
    ):
        yield url
