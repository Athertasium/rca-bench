"""write_batch against a migrated throwaway Postgres database."""

from typing import Any

import psycopg
import pytest

from rca_collector.worker.rows import Batch, rows_from_entry
from rca_collector.worker.store import write_batch

from .otlp_factory import (
    CHILD_ID,
    ROOT_ID,
    TRACE_ID,
    log_record,
    logs_request,
    span,
    traces_request,
)

pytestmark = pytest.mark.integration

Conn = psycopg.Connection[tuple[Any, ...]]
GRANDCHILD = bytes.fromhex("1111111111111111")


@pytest.fixture
def db(migrated_dsn: str) -> Any:
    with psycopg.connect(migrated_dsn, autocommit=True) as c:
        yield c


def _traces(*spans: Any) -> Batch:
    return rows_from_entry(b"traces", traces_request(*spans).SerializeToString())


def _summary(db: Conn) -> tuple[Any, ...]:
    row = db.execute(
        "SELECT span_count, error_count, root_span_id, root_span_name, service_name,"
        " start_ns, end_ns FROM traces WHERE trace_id = %s",
        (TRACE_ID.hex(),),
    ).fetchone()
    assert row is not None
    return tuple(row)


def test_writes_spans_events_and_summary(db: Conn) -> None:
    from opentelemetry.proto.trace.v1.trace_pb2 import Span

    child = span(CHILD_ID, parent=ROOT_ID, name="llm.call", start=1_100, end=1_900, error=True)
    child.events.append(Span.Event(time_unix_nano=1_800, name="exception"))
    result = write_batch(db, _traces(span(), child))
    assert (result.spans, result.events) == (2, 1)
    assert _summary(db) == (2, 1, ROOT_ID.hex(), "retrieve", "rag-qa", 1_000, 2_000)
    assert db.execute("SELECT count(*) FROM span_events").fetchone() == (1,)


def test_redelivery_is_idempotent(db: Conn) -> None:
    batch = _traces(span(), span(CHILD_ID, parent=ROOT_ID, error=True))
    write_batch(db, batch)
    again = write_batch(db, batch)
    assert again.spans == 0  # nothing new inserted
    assert _summary(db)[:2] == (2, 1)  # counts recomputed, not incremented
    assert db.execute("SELECT count(*) FROM spans").fetchone() == (2,)


def test_out_of_order_children_before_root(db: Conn) -> None:
    write_batch(db, _traces(span(GRANDCHILD, parent=CHILD_ID, name="tool", start=1_200, end=1_300)))
    count, _, root_id, root_name, *_ = _summary(db)
    assert (count, root_id, root_name) == (1, None, None)  # root not seen yet
    write_batch(db, _traces(span(name="agent.run", start=1_000, end=2_000)))
    count, _, root_id, root_name, _, start, end = _summary(db)
    assert (count, root_id, root_name, start, end) == (2, ROOT_ID.hex(), "agent.run", 1_000, 2_000)


def test_logs_deduplicated(db: Conn) -> None:
    batch = rows_from_entry(
        b"logs",
        logs_request(
            log_record("boom", trace_id=TRACE_ID, span_id=ROOT_ID, severity=17),
            log_record("hello"),
        ).SerializeToString(),
    )
    assert write_batch(db, batch).logs == 2
    assert write_batch(db, batch).logs == 0
    rows = db.execute("SELECT body, trace_id FROM logs ORDER BY id").fetchall()
    assert rows == [("boom", TRACE_ID.hex()), ("hello", None)]


def test_mixed_batch_is_one_transaction(db: Conn) -> None:
    good = _traces(span())
    bad = _traces(span(CHILD_ID, start=10, end=20))
    # Corrupt the second batch so the DB rejects it (receiver/rows would never allow this).
    poisoned = Batch(
        spans=(*good.spans, bad.spans[0].__class__(**{**bad.spans[0].__dict__, "end_ns": 1})),
        events=(),
        logs=(),
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        write_batch(db, poisoned)
    assert db.execute("SELECT count(*) FROM spans").fetchone() == (0,)  # rolled back
    assert db.execute("SELECT count(*) FROM traces").fetchone() == (0,)


def test_empty_batch_is_noop(db: Conn) -> None:
    assert write_batch(db, Batch()).spans == 0


def test_requires_autocommit_connection(migrated_dsn: str) -> None:
    with psycopg.connect(migrated_dsn) as c, pytest.raises(ValueError, match="autocommit"):
        write_batch(c, Batch())


def test_typed_facts_stored_and_queryable(db: Conn) -> None:
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    from rca_collector.otlp.codec import JSON, decode

    from .otlp_factory import fixture, python_sdk_golden

    js = decode(fixture("js_traces.json"), JSON, ExportTraceServiceRequest)
    for req in (js, python_sdk_golden()):
        write_batch(db, rows_from_entry(b"traces", req.SerializeToString()))
    rows = db.execute(
        "SELECT name, gen_ai_request_model, gen_ai_input_tokens, http_status_code, exception_type,"
        " code_filepath, code_lineno, gen_ai_tool_name, service_version, deployment_id"
        " FROM spans WHERE exception_type IS NOT NULL ORDER BY name"
    ).fetchall()
    assert rows == [
        ("chat claude-haiku-5-5", "claude-haiku-5-5", 812, 429, "RateLimitError",
         "src/summarize.ts", 42, None, "1.4.2", None),
        ("execute_tool search", None, None, None, "TimeoutError",
         "agent/tools.py", 88, "search", "2.0.1", "deploy-42"),
    ]  # fmt: skip
    plan = db.execute("EXPLAIN SELECT span_id FROM spans WHERE http_status_code >= 400").fetchall()
    assert plan  # query is valid against the new columns


def test_finish_reasons_array_round_trips(db: Conn) -> None:
    from .otlp_factory import kv

    s = span()
    s.attributes.append(kv("gen_ai.response.finish_reasons", "length"))
    write_batch(db, _traces(s))
    assert db.execute("SELECT gen_ai_finish_reasons FROM spans").fetchone() == (["length"],)
