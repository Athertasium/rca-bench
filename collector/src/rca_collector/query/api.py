"""Read-only HTTP query API over the trace store.

    GET /api/v1/traces                               list traces (?failed=true for failures)
    GET /api/v1/traces/{trace_id}                    trace as a tree (+ events)
    GET /api/v1/traces/{trace_id}/spans/{span_id}    one span in full
    GET /api/v1/traces/{trace_id}/logs               logs of a trace (?span_id= for one span)
    GET /api/v1/spans                                search spans
    GET /healthz

Handlers are sync (FastAPI runs them in its thread pool) on a sync psycopg pool:
async psycopg cannot use Windows' default Proactor event loop.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated, Any

import psycopg
from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse
from psycopg_pool import ConnectionPool, PoolTimeout

from rca_collector.query import repo
from rca_collector.query.cursor import InvalidCursorError
from rca_collector.query.models import (
    LogEntry,
    Page,
    SpanDetail,
    SpanSummary,
    TraceSummary,
    TraceTree,
)

log = logging.getLogger(__name__)

MAX_ATTR_FILTERS = 10
_TRACE_ID = r"^[0-9a-fA-F]{32}$"
_SPAN_ID = r"^[0-9a-fA-F]{16}$"

TraceId = Annotated[str, Path(pattern=_TRACE_ID, description="32 hex chars")]
SpanId = Annotated[str, Path(pattern=_SPAN_ID, description="16 hex chars")]
Limit = Annotated[int, Query(ge=1, le=200)]
Cursor = Annotated[str | None, Query(max_length=512)]
Ns = Annotated[int | None, Query(ge=0, description="unix nanoseconds")]
Text = Annotated[str | None, Query(min_length=1, max_length=256)]


def parse_attr_filter(raw: str) -> tuple[str, tuple[Any, ...]]:
    """``key=value`` → (key, candidate JSON values).

    The value always matches as a string; if it also parses as a finite JSON number
    or a boolean it matches that too (so ``code.lineno=88`` finds int 88 and "88").
    Keys containing "=" cannot be matched (the first "=" splits).
    """
    key, sep, value = raw.partition("=")
    if not sep or not key:
        raise HTTPException(422, f"attr filter must be key=value, got {raw[:100]!r}")
    candidates: list[Any] = [value]
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = None
    finite = isinstance(parsed, int | float) and math.isfinite(parsed)
    if isinstance(parsed, bool) or finite:  # not NaN/Infinity: invalid in Postgres JSON
        candidates.append(parsed)
    return key, tuple(candidates)


def _not_found(what: str) -> HTTPException:
    return HTTPException(404, f"{what} not found")


def create_query_app(pool: ConnectionPool[Any], *, max_trace_spans: int = 5_000) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        pool.open()
        try:
            yield
        finally:
            pool.close()

    app = FastAPI(title="rca-query", lifespan=lifespan, docs_url=None, redoc_url=None)
    _install_error_handlers(app)

    @contextmanager
    def conn() -> Iterator[psycopg.Connection[Any]]:
        with pool.connection() as c:
            yield c

    _register_trace_routes(app, conn, max_trace_spans)
    _register_span_routes(app, conn)

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        try:
            with conn() as c:
                c.execute("SELECT 1")
        except (psycopg.Error, PoolTimeout):
            return JSONResponse({"status": "database unavailable"}, 503)
        return JSONResponse({"status": "ok"})

    return app


ConnFactory = Callable[[], Any]


def _register_trace_routes(app: FastAPI, conn: ConnFactory, max_trace_spans: int) -> None:
    @app.get("/api/v1/traces")
    def list_traces(
        failed: bool = False,
        service: Text = None,
        since_ns: Ns = None,
        until_ns: Ns = None,
        limit: Limit = 50,
        cursor: Cursor = None,
    ) -> Page[TraceSummary]:
        q = repo.TraceQuery(failed, service, since_ns, until_ns, limit, cursor)
        with conn() as c:
            return repo.list_traces(c, q)

    @app.get("/api/v1/traces/{trace_id}")
    def get_trace(trace_id: TraceId) -> TraceTree:
        with conn() as c:
            tree = repo.get_trace(c, trace_id.lower(), max_trace_spans)
        if tree is None:
            raise _not_found("trace")
        return tree

    @app.get("/api/v1/traces/{trace_id}/spans/{span_id}")
    def get_span(trace_id: TraceId, span_id: SpanId) -> SpanDetail:
        with conn() as c:
            span = repo.get_span(c, trace_id.lower(), span_id.lower())
        if span is None:
            raise _not_found("span")
        return span

    @app.get("/api/v1/traces/{trace_id}/logs")
    def get_logs(
        trace_id: TraceId,
        span_id: Annotated[str | None, Query(pattern=_SPAN_ID)] = None,
        min_severity: Annotated[int | None, Query(ge=0, le=24)] = None,
        limit: Limit = 100,
        cursor: Cursor = None,
    ) -> Page[LogEntry]:
        q = repo.LogQuery(
            trace_id.lower(), span_id.lower() if span_id else None, min_severity, limit, cursor
        )
        with conn() as c:
            return repo.get_logs(c, q)


def _register_span_routes(app: FastAPI, conn: ConnFactory) -> None:
    @app.get("/api/v1/spans")
    def search_spans(
        trace_id: Annotated[str | None, Query(pattern=_TRACE_ID)] = None,
        service: Text = None,
        name: Text = None,
        name_contains: Text = None,
        status: repo.SpanStatus | None = None,
        exception_type: Text = None,
        error_type: Text = None,
        min_http_status: Annotated[int | None, Query(ge=100, le=599)] = None,
        model: Text = None,
        tool: Text = None,
        deployment_id: Text = None,
        service_version: Text = None,
        min_duration_ns: Ns = None,
        attr: Annotated[list[str] | None, Query(max_length=MAX_ATTR_FILTERS)] = None,
        since_ns: Ns = None,
        until_ns: Ns = None,
        order: repo.Order = "desc",
        limit: Limit = 50,
        cursor: Cursor = None,
    ) -> Page[SpanSummary]:
        q = repo.SpanQuery(
            trace_id=trace_id.lower() if trace_id else None,
            service=service, name=name, name_contains=name_contains, status=status,
            exception_type=exception_type, error_type=error_type,
            min_http_status=min_http_status, model=model, tool=tool,
            deployment_id=deployment_id, service_version=service_version,
            min_duration_ns=min_duration_ns,
            attributes=tuple(parse_attr_filter(a) for a in attr or ()),
            since_ns=since_ns, until_ns=until_ns, order=order, limit=limit, cursor=cursor,
        )  # fmt: skip
        with conn() as c:
            return repo.search_spans(c, q)


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(InvalidCursorError)
    async def bad_cursor(_: Request, err: InvalidCursorError) -> JSONResponse:
        return JSONResponse({"detail": f"invalid cursor: {err}"}, 400)

    @app.exception_handler(psycopg.DataError)
    async def bad_value(_: Request, err: psycopg.DataError) -> JSONResponse:
        # e.g. a NUL byte in a filter: Postgres text cannot hold it
        return JSONResponse({"detail": f"invalid parameter value: {str(err)[:200]}"}, 400)

    @app.exception_handler(psycopg.errors.QueryCanceled)
    async def timed_out(_: Request, err: psycopg.errors.QueryCanceled) -> JSONResponse:
        log.warning("query cancelled (statement_timeout?): %.200s", err)
        return JSONResponse({"detail": "query timed out; narrow the filters"}, 503)

    @app.exception_handler(PoolTimeout)
    @app.exception_handler(psycopg.OperationalError)
    async def db_down(_: Request, err: Exception) -> JSONResponse:
        log.warning("database unavailable: %.200s", err)
        return JSONResponse({"detail": "database unavailable"}, 503, headers={"Retry-After": "5"})
