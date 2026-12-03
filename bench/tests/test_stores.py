from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest

from rca_bench import stores
from rca_bench.errors import BenchError

ADMIN = os.environ.get("DATABASE_URL", "postgresql://rca:rca@127.0.0.1:5432/rca")
T1, T2 = "1" * 32, "2" * 32


def test_database_url() -> None:
    url = stores.database_url("postgresql://u:p@h:5432/rca?sslmode=disable", "x")
    assert url == "postgresql://u:p@h:5432/x?sslmode=disable"
    with pytest.raises(BenchError):
        stores.database_url("host=h dbname=x", "x")


@pytest.mark.parametrize("name", ["rca", "rca_bench_", "rca_bench_0000000g", "postgres"])
def test_only_benchmark_databases_are_dropped(name: str) -> None:
    with pytest.raises(BenchError, match="not a benchmark database"):
        stores.drop(ADMIN, name)


@pytest.fixture
def pair() -> Iterator[tuple[str, str, str]]:
    name = f"rca_bench_{uuid.uuid4().hex[:8]}"
    try:
        store = stores.create(ADMIN, name)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable; run `docker compose up -d`")
    try:
        yield name, store, stores.create(ADMIN, f"{name}_view")
    finally:
        stores.drop(ADMIN, f"{name}_view")
        stores.drop(ADMIN, name)


def _insert(url: str, trace: str) -> None:
    with psycopg.connect(url) as conn:
        conn.execute("INSERT INTO traces (trace_id) VALUES (%s)", (trace,))
        conn.execute(
            "INSERT INTO spans (trace_id, span_id, name, kind, status_code, start_ns, end_ns,"
            " attributes) VALUES (%s, %s, 'a\tb\n', 'internal', 'error', 1, 5, '{\"k\": \"v\"}')",
            (trace, trace[:16]),
        )


def _traces(url: str) -> list[tuple[str, int]]:
    with psycopg.connect(url) as conn:
        return conn.execute("SELECT trace_id, duration_ns FROM spans ORDER BY 1").fetchall()


@pytest.mark.integration
def test_view_holds_exactly_the_exposed_traces(pair: tuple[str, str, str]) -> None:
    _, store, view = pair
    _insert(store, T1)
    _insert(store, T2)
    stores.expose(store, view, [T1, T2, T1])
    assert _traces(view) == [(T1, 4), (T2, 4)]
    stores.expose(store, view, [T2])
    assert _traces(view) == [(T2, 4)]
    with pytest.raises(BenchError, match="only 1 of 2"):
        stores.expose(store, view, [T1, "3" * 32])
    assert _traces(view) == [(T2, 4)]  # rolled back


@pytest.mark.integration
def test_read_spans(pair: tuple[str, str, str]) -> None:
    _, store, _ = pair
    _insert(store, T1)
    _insert(store, T2)
    assert stores.read_spans(store, [T1, "3" * 32]) == {T1: {T1[:16]: "a\tb\n"}}


@pytest.mark.integration
def test_exists_and_exclusive(pair: tuple[str, str, str]) -> None:
    name, _, _ = pair
    assert stores.exists(ADMIN, name)
    assert not stores.exists(ADMIN, "rca_bench_zzz")
    busy = pytest.raises(BenchError, match="another process")
    with stores.exclusive(ADMIN, name), busy, stores.exclusive(ADMIN, name):
        pass
    with stores.exclusive(ADMIN, name):
        pass
