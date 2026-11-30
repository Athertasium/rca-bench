"""Run the query API:  uv run rca-query   (env: DATABASE_URL, QUERY_HOST/PORT, ...)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import psycopg
import uvicorn
from psycopg import IsolationLevel
from psycopg_pool import ConnectionPool

from rca_collector.query.api import create_query_app
from rca_collector.settings import int_env


@dataclass(frozen=True)
class QuerySettings:
    database_url: str
    host: str = "127.0.0.1"  # read API exposes trace data: localhost unless set explicitly
    port: int = 8001
    pool_max: int = 8
    statement_timeout_ms: int = 5_000
    max_trace_spans: int = 5_000

    @classmethod
    def from_env(cls) -> QuerySettings:
        dsn = os.environ.get("DATABASE_URL", "").strip()
        if not dsn:
            raise SystemExit("DATABASE_URL is required")
        d = cls(database_url=dsn)
        return cls(
            database_url=dsn,
            host=os.environ.get("QUERY_HOST", d.host),
            port=int_env("QUERY_PORT", d.port),
            pool_max=int_env("QUERY_POOL_MAX", d.pool_max),
            statement_timeout_ms=int_env("QUERY_STATEMENT_TIMEOUT_MS", d.statement_timeout_ms),
            max_trace_spans=int_env("QUERY_MAX_TRACE_SPANS", d.max_trace_spans),
        )


def _configure(conn: psycopg.Connection[Any]) -> None:
    # Read-only, and one snapshot per request so a trace's spans and events agree.
    conn.read_only = True
    conn.isolation_level = IsolationLevel.REPEATABLE_READ


def build_pool(
    database_url: str,
    *,
    max_size: int = 8,
    statement_timeout_ms: int = 5_000,
    timeout_s: float = 5.0,
) -> ConnectionPool[Any]:
    """A closed pool; the app opens it on startup and closes it on shutdown."""
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        timeout=timeout_s,  # wait for a free connection, then PoolTimeout -> 503
        # prepare_threshold=None: no server-side prepared statements, so the planner
        # always sees literal values and can use partial indexes (e.g. http >= 400).
        kwargs={
            "options": f"-c statement_timeout={statement_timeout_ms}",
            "prepare_threshold": None,
        },
        check=ConnectionPool.check_connection,  # survive a Postgres restart
        configure=_configure,
        open=False,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = QuerySettings.from_env()
    pool = build_pool(
        settings.database_url,
        max_size=settings.pool_max,
        statement_timeout_ms=settings.statement_timeout_ms,
    )
    app = create_query_app(pool, max_trace_spans=settings.max_trace_spans)
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
