"""Fixtures: in-memory span capture, a real mock-llm server, a throwaway Postgres DB."""

import os
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
import uvicorn
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rca_mock_llm.api import create_app
from rca_mock_llm.config import load_config
from rca_mock_llm.engine import MockEngine
from rca_tool_agent.config import Settings
from rca_tool_agent.db import OrderStore, connect

APP = Path(__file__).resolve().parent.parent
MOCK_CONFIGS = [APP.parent / "mock-llm" / "responses" / "example.yaml", APP / "mock"]
ADMIN_DSN = os.environ.get("DATABASE_URL", "postgresql://rca:rca@localhost:5432/rca")

_EXPORTER = InMemorySpanExporter()


def _install_exporter() -> None:
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))


_install_exporter()


class SpanCapture:
    """The finished tool-agent spans of the current test.

    Only the app's instrumentation scope: FastAPI emits its own spans, and the
    in-thread mock-llm server would otherwise show up here (in real runs it is a
    separate process without a tracer provider)."""

    def get_finished_spans(self) -> tuple[ReadableSpan, ...]:
        return tuple(
            s
            for s in _EXPORTER.get_finished_spans()
            if s.instrumentation_scope is not None
            and s.instrumentation_scope.name == "rca_tool_agent"
        )

    def clear(self) -> None:
        _EXPORTER.clear()

    def by_name(self) -> dict[str, list[ReadableSpan]]:
        out: dict[str, list[ReadableSpan]] = {}
        for span in self.get_finished_spans():
            out.setdefault(span.name, []).append(span)
        return out


@pytest.fixture
def spans() -> Iterator[SpanCapture]:
    _EXPORTER.clear()
    yield SpanCapture()
    _EXPORTER.clear()


@pytest.fixture
def mock_llm() -> Iterator[tuple[str, MockEngine]]:
    """(base URL incl. /v1, engine) of a mock-llm server on a free port."""
    engine = MockEngine(load_config(MOCK_CONFIGS))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(engine), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "mock-llm did not start"
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/v1", engine
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def pg_dsn() -> Iterator[str]:
    name = f"rca_tool_test_{uuid.uuid4().hex[:10]}"
    try:
        admin = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as err:  # pragma: no cover - env dependent
        pytest.skip(f"Postgres not reachable ({err}); run `docker compose up -d`")
    with admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        params = conninfo_to_dict(ADMIN_DSN)
        params["dbname"] = name
        try:
            yield make_conninfo(**params)  # type: ignore[arg-type]
        finally:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


@pytest.fixture
def seeded_dsn(pg_dsn: str) -> str:
    with connect(pg_dsn) as conn:
        OrderStore(conn).seed()
    return pg_dsn


@pytest.fixture
def make_settings(mock_llm: tuple[str, MockEngine]) -> Callable[..., Settings]:
    """Settings against the in-thread mock (fast retries); override any field."""
    base_url = mock_llm[0]

    def make(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "database_url": "",
            "llm_base_url": base_url,
            "fx_url": base_url.removesuffix("/v1") + "/stub/fx-rates",
            "llm_max_retries": 2,
            "llm_max_backoff_s": 0.05,
            "llm_timeout_s": 5.0,
            "http_timeout_s": 5.0,
        }
        values.update(overrides)
        return Settings(**values)

    return make


@pytest.fixture
def settings(make_settings: Callable[..., Settings], seeded_dsn: str) -> Settings:
    return make_settings(database_url=seeded_dsn)
