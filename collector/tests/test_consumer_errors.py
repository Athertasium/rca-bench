"""Error classification and poison handling in the stream consumer."""

from collections.abc import Iterator
from typing import Any, cast

import psycopg
import pytest
import redis

from rca_collector.worker.consumer import ConsumerConfig, StreamConsumer, is_data_error

from .conftest import REDIS_URL
from .otlp_factory import CHILD_ID, log_record, logs_request, span, traces_request


@pytest.mark.parametrize(
    ("err", "expected"),
    [
        (psycopg.errors.CheckViolation("x"), True),  # 23514
        (psycopg.errors.NumericValueOutOfRange("x"), True),  # 22003
        (psycopg.errors.ProgramLimitExceeded("x"), True),  # 54000, an OperationalError
        (psycopg.errors.UndefinedTable("x"), False),  # 42P01: config problem, retry
        (psycopg.errors.InsufficientPrivilege("x"), False),  # 42501
        (psycopg.OperationalError("connection refused"), False),  # no sqlstate
        (ValueError("x"), False),
    ],
)
def test_is_data_error(err: BaseException, expected: bool) -> None:
    assert is_data_error(err) is expected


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
    rds: redis.Redis, db: Any, stream: str, name: str = "w1", **kw: Any
) -> StreamConsumer:
    c = StreamConsumer(rds, db, ConsumerConfig(stream=stream, consumer=name, block_ms=100, **kw))
    c.ensure_group()
    return c


def _add(rds: redis.Redis, stream: str, payload: bytes, kind: bytes = b"traces") -> bytes:
    entry_id: bytes = rds.xadd(
        stream, {"kind": kind, "payload": payload, "item_count": 1, "received_ns": 1}
    )  # type: ignore[assignment]
    return entry_id


def _dead(rds: redis.Redis, stream: str) -> list[tuple[bytes, dict[bytes, bytes]]]:
    return cast(list[tuple[bytes, dict[bytes, bytes]]], rds.xrange(f"{stream}:dead"))


def _pending(rds: redis.Redis, c: StreamConsumer) -> int:
    return int(rds.xpending(c.config.stream, c.config.group)["pending"])


@pytest.mark.integration
def test_config_errors_are_retried_not_dead_lettered(
    rds: redis.Redis, db: Any, stream_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_table(*_: Any) -> Any:
        raise psycopg.errors.UndefinedTable('relation "spans" does not exist')

    monkeypatch.setattr("rca_collector.worker.consumer.write_batch", missing_table)
    c = _consumer(rds, db, stream_name)
    _add(rds, stream_name, traces_request(span()).SerializeToString())
    with pytest.raises(psycopg.errors.UndefinedTable):
        c.run_once()
    assert _pending(rds, c) == 1
    assert rds.xlen(f"{stream_name}:dead") == 0


@pytest.mark.integration
def test_oversized_value_is_dead_lettered(rds: redis.Redis, db: Any, stream_name: str) -> None:
    """A span name too large for its btree index raises 54000 (an OperationalError)."""
    import random
    import string

    c = _consumer(rds, db, stream_name)
    _add(rds, stream_name, traces_request(span()).SerializeToString())
    huge = "".join(random.choices(string.ascii_letters, k=10_000))  # noqa: S311 - incompressible
    _add(rds, stream_name, traces_request(span(CHILD_ID, name=huge)).SerializeToString())
    result = c.run_once()
    assert (result.spans, result.dead_lettered) == (1, 1)
    assert _pending(rds, c) == 0


@pytest.mark.integration
def test_decoder_crash_is_dead_lettered(
    rds: redis.Redis, db: Any, stream_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any, **__: Any) -> Any:
        raise RecursionError("decoder bug")

    monkeypatch.setattr("rca_collector.worker.consumer.rows_from_entry", boom)
    c = _consumer(rds, db, stream_name)
    _add(rds, stream_name, traces_request(span()).SerializeToString())
    assert c.run_once().dead_lettered == 1
    [(_, fields)] = _dead(rds, stream_name)
    assert b"decoder crashed" in fields[b"error"]


@pytest.mark.integration
def test_poison_entry_dead_lettered_after_max_deliveries(
    rds: redis.Redis, db: Any, stream_name: str
) -> None:
    crashed = _consumer(rds, db, stream_name, name="crashed")
    _add(rds, stream_name, traces_request(span()).SerializeToString())
    rds.xreadgroup(crashed.config.group, "crashed", {stream_name: ">"}, count=10)  # delivery 1
    survivor = _consumer(rds, db, stream_name, name="survivor", claim_idle_ms=0, max_deliveries=1)
    result = survivor.run_once()  # reclaim = delivery 2 > 1
    assert (result.entries, result.dead_lettered, result.spans) == (1, 1, 0)
    assert _pending(rds, survivor) == 0
    [(_, fields)] = _dead(rds, stream_name)
    assert b"poison" in fields[b"error"]


@pytest.mark.integration
def test_deleted_pending_entries_do_not_block(rds: redis.Redis, db: Any, stream_name: str) -> None:
    crashed = _consumer(rds, db, stream_name, name="crashed")
    gone = _add(rds, stream_name, traces_request(span()).SerializeToString())
    rds.xreadgroup(crashed.config.group, "crashed", {stream_name: ">"}, count=10)
    rds.xdel(stream_name, gone)  # entry vanishes while still pending
    survivor = _consumer(rds, db, stream_name, name="survivor", claim_idle_ms=0)
    survivor.run_once()
    assert _pending(rds, survivor) == 0


@pytest.mark.integration
def test_identical_logs_in_one_export_both_stored(
    rds: redis.Redis, db: Any, stream_name: str
) -> None:
    c = _consumer(rds, db, stream_name)
    _add(
        rds,
        stream_name,
        logs_request(log_record("dup"), log_record("dup")).SerializeToString(),
        b"logs",
    )
    assert c.run_once().logs == 2
