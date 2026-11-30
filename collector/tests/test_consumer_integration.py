"""Stream consumer + end-to-end (HTTP receiver -> Redis -> worker -> Postgres)."""

from collections.abc import Iterator
from typing import Any, cast

import psycopg
import pytest
import redis
from fastapi.testclient import TestClient

from rca_collector.api import create_app
from rca_collector.queue import RedisStreamQueue
from rca_collector.settings import CollectorSettings
from rca_collector.worker.consumer import ConsumerConfig, StreamConsumer

from .conftest import REDIS_URL
from .otlp_factory import (
    CHILD_ID,
    ROOT_ID,
    TRACE_ID,
    fixture,
    log_record,
    logs_request,
    python_sdk_golden,
    span,
    traces_request,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def rds() -> Iterator[redis.Redis]:
    client = redis.Redis.from_url(REDIS_URL)
    yield client
    client.close()


@pytest.fixture
def db(migrated_dsn: str) -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(migrated_dsn, autocommit=True) as c:
        yield c


def _consumer(
    rds: redis.Redis, db: psycopg.Connection[Any], stream: str, name: str = "w1", **kw: Any
) -> StreamConsumer:
    cfg = ConsumerConfig(stream=stream, consumer=name, block_ms=100, **kw)
    c = StreamConsumer(rds, db, cfg)
    c.ensure_group()
    return c


def _add(rds: redis.Redis, stream: str, kind: bytes, payload: bytes, count: int = 1) -> None:
    rds.xadd(stream, {"kind": kind, "payload": payload, "item_count": count, "received_ns": 1})


def _count(db: psycopg.Connection[Any], table: str) -> int:
    row = db.execute(f"SELECT count(*) FROM {table}").fetchone()  # noqa: S608
    assert row is not None
    return int(row[0])


def test_consumes_acks_and_deletes(rds: redis.Redis, db: Any, stream_name: str) -> None:
    c = _consumer(rds, db, stream_name)
    _add(
        rds,
        stream_name,
        b"traces",
        traces_request(span(), span(CHILD_ID, parent=ROOT_ID)).SerializeToString(),
        2,
    )
    _add(rds, stream_name, b"logs", logs_request(log_record()).SerializeToString())
    result = c.run_once()
    assert (result.entries, result.spans, result.logs, result.dead_lettered) == (2, 2, 1, 0)
    assert (_count(db, "spans"), _count(db, "logs")) == (2, 1)
    assert rds.xlen(stream_name) == 0  # XDEL after commit
    assert rds.xpending(stream_name, c.config.group)["pending"] == 0
    assert c.run_once().entries == 0  # nothing left


def test_ensure_group_is_idempotent(rds: redis.Redis, db: Any, stream_name: str) -> None:
    c = _consumer(rds, db, stream_name)
    c.ensure_group()


def test_bad_entries_dead_lettered(rds: redis.Redis, db: Any, stream_name: str) -> None:
    c = _consumer(rds, db, stream_name)
    _add(rds, stream_name, b"traces", b"\xff\xff\xff")
    _add(rds, stream_name, b"metrics", b"")
    _add(rds, stream_name, b"traces", traces_request(span()).SerializeToString())
    result = c.run_once()
    assert (result.spans, result.dead_lettered) == (1, 2)
    dead = cast(list[tuple[bytes, dict[bytes, bytes]]], rds.xrange(f"{stream_name}:dead"))
    assert len(dead) == 2
    assert all(b"error" in fields and b"source_id" in fields for _, fields in dead)
    assert rds.xlen(stream_name) == 0


def test_db_rejection_isolates_poison_entry(
    rds: redis.Redis, db: Any, stream_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a batch fails with a data error, retry entries one by one; only the bad one dies."""
    from rca_collector.worker.store import write_batch as real_write

    def picky_write(conn: Any, batch: Any) -> Any:
        if any(s.name == "poison" for s in batch.spans):
            raise psycopg.errors.CheckViolation("simulated constraint failure")
        return real_write(conn, batch)

    monkeypatch.setattr("rca_collector.worker.consumer.write_batch", picky_write)
    c = _consumer(rds, db, stream_name)
    _add(rds, stream_name, b"traces", traces_request(span()).SerializeToString())
    _add(
        rds,
        stream_name,
        b"traces",
        traces_request(span(CHILD_ID, name="poison")).SerializeToString(),
    )
    result = c.run_once()
    assert (result.spans, result.dead_lettered) == (1, 1)
    assert _count(db, "spans") == 1
    assert rds.xlen(f"{stream_name}:dead") == 1


def test_db_outage_leaves_entries_pending(
    rds: redis.Redis, db: Any, stream_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(*_: Any) -> Any:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr("rca_collector.worker.consumer.write_batch", down)
    c = _consumer(rds, db, stream_name)
    _add(rds, stream_name, b"traces", traces_request(span()).SerializeToString())
    with pytest.raises(psycopg.OperationalError):
        c.run_once()
    assert rds.xpending(stream_name, c.config.group)["pending"] == 1  # not acked
    assert rds.xlen(f"{stream_name}:dead") == 0  # not dead-lettered either


def test_stale_pending_entries_reclaimed(rds: redis.Redis, db: Any, stream_name: str) -> None:
    crashed = _consumer(rds, db, stream_name, name="crashed")
    _add(rds, stream_name, b"traces", traces_request(span()).SerializeToString())
    # "crashed" reads the entry but dies before acking it.
    rds.xreadgroup(crashed.config.group, "crashed", {stream_name: ">"}, count=10)
    survivor = _consumer(rds, db, stream_name, name="survivor", claim_idle_ms=0)
    result = survivor.run_once()
    assert (result.entries, result.spans) == (1, 1)
    assert rds.xpending(stream_name, survivor.config.group)["pending"] == 0


def test_end_to_end_http_to_postgres(rds: redis.Redis, db: Any, stream_name: str) -> None:
    """Done-when for step 1.3: send over OTLP/HTTP -> rows in Postgres."""
    queue = RedisStreamQueue(REDIS_URL, stream=stream_name)
    with TestClient(create_app(CollectorSettings(), queue)) as http:
        pb = {"Content-Type": "application/x-protobuf"}
        assert (
            http.post(
                "/v1/traces", content=python_sdk_golden().SerializeToString(), headers=pb
            ).status_code
            == 200
        )
        js = {"Content-Type": "application/json"}
        assert (
            http.post("/v1/traces", content=fixture("js_traces.json"), headers=js).status_code
            == 200
        )
        assert http.post("/v1/logs", content=fixture("js_logs.json"), headers=js).status_code == 200
        logs = logs_request(log_record("linked", trace_id=TRACE_ID, span_id=ROOT_ID))
        assert (
            http.post("/v1/logs", content=logs.SerializeToString(), headers=pb).status_code == 200
        )

    c = _consumer(rds, db, stream_name)
    result = c.run_once()
    assert result.entries == 4
    assert (_count(db, "spans"), _count(db, "logs"), _count(db, "traces")) == (4, 3, 2)
    assert _count(db, "span_events") == 2
    failed = db.execute(
        "SELECT service_name, root_span_name, span_count, error_count FROM traces"
        " WHERE error_count > 0 ORDER BY service_name"
    ).fetchall()
    assert failed == [("notes-pipeline", "pipeline.run", 2, 2), ("tool-agent", "agent.run", 2, 1)]
    assert rds.xlen(stream_name) == 0
