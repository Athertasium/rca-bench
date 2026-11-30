"""Schema + migration runner against a real Postgres (docker compose up -d)."""

from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb

from rca_collector.db.migrate import (
    Migration,
    MigrationError,
    applied_versions,
    bundled_migrations,
    main,
    migrate,
)

pytestmark = pytest.mark.integration

Conn = psycopg.Connection[tuple[Any, ...]]

TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
SPAN = "00f067aa0ba902b7"
CHILD = "b7ad6b7169203331"


def _tables(conn: Conn) -> set[str]:
    rows = conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    ).fetchall()
    return {r[0] for r in rows}


def _insert_trace(conn: Conn, trace_id: str = TRACE) -> None:
    conn.execute("INSERT INTO traces (trace_id) VALUES (%s)", (trace_id,))


def _insert_span(conn: Conn, span_id: str = SPAN, **over: Any) -> None:
    row: dict[str, Any] = {
        "trace_id": TRACE,
        "span_id": span_id,
        "parent_span_id": None,
        "name": "retrieve",
        "kind": "internal",
        "start_ns": 1_700_000_000_000_000_000,
        "end_ns": 1_700_000_000_250_000_000,
    } | over
    cols = ", ".join(row)
    vals = ", ".join(f"%({k})s" for k in row)
    conn.execute(f"INSERT INTO spans ({cols}) VALUES ({vals})", row)  # noqa: S608


# --- runner -----------------------------------------------------------------


def test_applies_all_and_is_idempotent(conn: Conn) -> None:
    done = migrate(conn)
    assert [m.version for m in done] == [m.version for m in bundled_migrations()]
    assert {"traces", "spans", "span_events", "logs", "schema_migrations"} <= _tables(conn)
    assert migrate(conn) == []
    assert set(applied_versions(conn)) == {m.version for m in bundled_migrations()}


def test_checksum_drift_is_rejected(conn: Conn) -> None:
    migrate(conn)
    tampered = (Migration(1, "init", "SELECT 'edited';"), *bundled_migrations()[1:])
    with pytest.raises(MigrationError, match="checksum"):
        migrate(conn, tampered)


def test_unknown_applied_version_is_rejected(conn: Conn) -> None:
    migrate(conn)
    with pytest.raises(MigrationError, match="unknown"):
        migrate(conn, ())


def test_failed_migration_rolls_back(conn: Conn) -> None:
    bad = (
        Migration(1, "ok", "CREATE TABLE t_ok (id int);"),
        Migration(2, "bad", "CREATE TABLE t_bad (id int); SELECT nope_not_a_column;"),
    )
    with pytest.raises(psycopg.Error):
        migrate(conn, bad)
    assert "t_ok" in _tables(conn)
    assert "t_bad" not in _tables(conn)
    assert set(applied_versions(conn)) == {1}


def test_cli_applies(temp_db_dsn: str) -> None:
    assert main(["--dsn", temp_db_dsn]) == 0
    with psycopg.connect(temp_db_dsn) as c:
        assert "spans" in _tables(c)
    assert main(["--dsn", temp_db_dsn]) == 0  # second run is a no-op


def test_cli_reports_failure(conn: Conn, temp_db_dsn: str) -> None:
    conn.execute(
        "CREATE TABLE schema_migrations (version int PRIMARY KEY, name text,"
        " checksum char(64), applied_at timestamptz)"
    )
    conn.execute("INSERT INTO schema_migrations VALUES (999, 'future', %s, now())", ("0" * 64,))
    assert main(["--dsn", temp_db_dsn]) == 1


# --- schema constraints ------------------------------------------------------


@pytest.fixture
def db(conn: Conn) -> Conn:
    migrate(conn)
    return conn


def test_valid_trace_and_span_tree(db: Conn) -> None:
    _insert_trace(db)
    _insert_span(db)
    _insert_span(db, CHILD, parent_span_id=SPAN, name="llm.call", status_code="error")
    row = db.execute(
        "SELECT duration_ns, service_name, attributes, span_id FROM spans WHERE span_id = %s",
        (SPAN,),
    ).fetchone()
    assert row is not None
    assert row[0] == 250_000_000
    assert row[1] == "unknown_service"
    assert row[2] == {}
    assert row[3] == SPAN  # TEXT domain: no CHAR padding


@pytest.mark.parametrize(
    "over",
    [
        {"span_id": "00F067AA0BA902B7"},  # uppercase hex
        {"span_id": "00f067aa"},  # too short
        {"span_id": "0000000000000000"},  # OTel invalid (all zeros)
        {"parent_span_id": "xyz"},
        {"kind": "weird"},
        {"status_code": "failed"},
        {"end_ns": 1},  # ends before it starts
    ],
)
def test_span_constraints(db: Conn, over: dict[str, Any]) -> None:
    _insert_trace(db)
    with pytest.raises(psycopg.errors.IntegrityError):
        _insert_span(db, **over)


def test_duplicate_span_conflicts(db: Conn) -> None:
    _insert_trace(db)
    _insert_span(db)
    with pytest.raises(psycopg.errors.UniqueViolation):
        _insert_span(db)


def test_span_requires_trace_row(db: Conn) -> None:
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        _insert_span(db)


def test_events_cascade_with_trace(db: Conn) -> None:
    _insert_trace(db)
    _insert_span(db)
    db.execute(
        "INSERT INTO span_events (trace_id, span_id, event_index, name, time_ns, attributes)"
        " VALUES (%s, %s, 0, 'exception', 1, %s)",
        (TRACE, SPAN, Jsonb({"exception.type": "TimeoutError"})),
    )
    db.execute("DELETE FROM traces WHERE trace_id = %s", (TRACE,))
    assert db.execute("SELECT count(*) FROM spans").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM span_events").fetchone() == (0,)


def test_logs_dedup_and_optional_trace_link(db: Conn) -> None:
    key = "a" * 64
    db.execute(
        "INSERT INTO logs (dedup_key, severity_number, body) VALUES (%s, 17, %s)",
        (key, Jsonb("boom")),
    )
    with pytest.raises(psycopg.errors.UniqueViolation):
        db.execute("INSERT INTO logs (dedup_key) VALUES (%s)", (key,))
    with pytest.raises(psycopg.errors.IntegrityError):
        db.execute("INSERT INTO logs (dedup_key, severity_number) VALUES (%s, 99)", ("b" * 64,))
    with pytest.raises(psycopg.errors.IntegrityError):
        db.execute("INSERT INTO logs (dedup_key, trace_id) VALUES (%s, 'nothex')", ("c" * 64,))


def test_expected_indexes_exist(db: Conn) -> None:
    rows = db.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'").fetchall()
    names = {r[0] for r in rows}
    assert {
        "traces_start_idx",
        "traces_errors_idx",
        "spans_errors_idx",
        "spans_service_start_idx",
        "spans_name_idx",
        "spans_attributes_gin",
        "logs_trace_span_idx",
        "logs_service_time_idx",
        "logs_errors_idx",
    } <= names


def test_requires_autocommit(temp_db_dsn: str) -> None:
    with psycopg.connect(temp_db_dsn) as c, pytest.raises(MigrationError, match="autocommit"):
        migrate(c)


def test_ns_timestamps_keep_full_precision(db: Conn) -> None:
    _insert_trace(db)
    start = 1_732_960_123_456_789_123  # nanosecond digits must survive
    _insert_span(db, start_ns=start, end_ns=start + 1)
    assert db.execute("SELECT start_ns, duration_ns FROM spans").fetchone() == (start, 1)
