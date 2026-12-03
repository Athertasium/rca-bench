"""Postgres databases of a run.

    rca_bench_<id>        every trace of the run (kept: a run can be resumed for days)
    rca_bench_<id>_view   what the agent may see while it investigates ONE trace

The agent's tools read across traces (search_spans, deploy_meta). On the full store it
would find other faults' failures there, and "the previous deployment" would be whichever
fault happened to run before. The view holds only the healthy runs of the same app plus
the investigated trace: it worked, then it broke.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg import sql

from rca_bench.errors import BenchError
from rca_collector.db.migrate import migrate

Conn = psycopg.Connection[Any]
_NAME = re.compile(r"rca_bench_[0-9a-f]{8}(_view)?")
_TABLES = ("traces", "spans", "span_events", "logs")  # parents first (foreign keys)


def database_url(admin_url: str, name: str) -> str:
    """`admin_url` pointing at another database (the apps need a postgresql:// URL)."""
    parts = urlsplit(admin_url)
    if parts.scheme not in {"postgresql", "postgres"} or not parts.netloc:
        raise BenchError("the database must be given as a postgresql:// URL")
    return urlunsplit(parts._replace(path=f"/{name}"))


def _checked(name: str) -> sql.Identifier:
    if not _NAME.fullmatch(name):
        raise BenchError(f"not a benchmark database: {name!r}")
    return sql.Identifier(name)


def _connect(url: str, *, autocommit: bool = False) -> Conn:
    return psycopg.connect(url, autocommit=autocommit, connect_timeout=5)


def exists(admin_url: str, name: str) -> bool:
    with _connect(admin_url) as conn:
        row = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
    return row is not None


def drop(admin_url: str, name: str) -> None:
    statement = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(_checked(name))
    with _connect(admin_url, autocommit=True) as conn:
        conn.execute(statement)


def create(admin_url: str, name: str) -> str:
    """A fresh, migrated database (any previous one is dropped); returns its URL."""
    url = database_url(admin_url, name)
    drop(admin_url, name)
    with _connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(_checked(name)))
    with _connect(url, autocommit=True) as conn:
        migrate(conn)
    return url


@contextmanager
def exclusive(admin_url: str, name: str) -> Iterator[None]:
    """One process per run; released by the server even if the holder is killed."""
    with _connect(admin_url, autocommit=True) as conn:
        row = conn.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (name,)
        ).fetchone()
        if not row or not row[0]:
            raise BenchError(f"{name} is already being worked on by another process")
        yield


def _columns(conn: Conn, table: str) -> list[str]:
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name = %s AND is_generated = 'NEVER'"
        " ORDER BY ordinal_position",
        (table,),
    ).fetchall()
    if not rows:
        raise BenchError(f"no table {table} in the trace store")
    return [r[0] for r in rows]


def _copy(src: Conn, dst: Conn, table: str, trace_ids: list[str]) -> None:
    cols = sql.SQL(", ").join(map(sql.Identifier, _columns(src, table)))
    name = sql.Identifier(table)
    read = sql.SQL("COPY (SELECT {} FROM {} WHERE trace_id = ANY({})) TO STDOUT").format(
        cols, name, sql.Literal(trace_ids)
    )
    write = sql.SQL("COPY {} ({}) FROM STDIN").format(name, cols)
    with src.cursor().copy(read) as reader, dst.cursor().copy(write) as writer:
        for chunk in reader:
            writer.write(chunk)


def expose(store_url: str, view_url: str, trace_ids: Sequence[str]) -> None:
    """Make the view contain exactly these traces (with spans, events and logs)."""
    wanted = sorted(set(trace_ids))
    with _connect(store_url) as src, _connect(view_url) as dst:
        tables = sql.SQL(", ").join(map(sql.Identifier, _TABLES))
        dst.execute(sql.SQL("TRUNCATE {}").format(tables))
        for table in _TABLES:
            _copy(src, dst, table, wanted)
        row = dst.execute("SELECT count(*) FROM traces").fetchone()
        found = row[0] if row else 0
        if found != len(wanted):
            raise BenchError(f"the trace store has only {found} of {len(wanted)} traces")


def read_spans(store_url: str, trace_ids: Sequence[str]) -> dict[str, dict[str, str]]:
    """{trace_id: {span_id: span name}} of the traces that are in the store."""
    found: dict[str, dict[str, str]] = {}
    with _connect(store_url) as conn:
        rows = conn.execute(
            "SELECT trace_id, span_id, name FROM spans WHERE trace_id = ANY(%s)"
            " ORDER BY trace_id, span_id",
            (list(trace_ids),),
        )
        for trace_id, span_id, name in rows:
            found.setdefault(trace_id, {})[span_id] = name
    return found
