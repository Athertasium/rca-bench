import os
import uuid

import pytest
import redis.asyncio as aioredis

from rca_collector.queue import (
    InMemoryQueue,
    QueueFullError,
    QueueUnavailableError,
    RedisStreamQueue,
)

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")


async def test_in_memory_queue() -> None:
    q = InMemoryQueue()
    entry_id = await q.publish("traces", b"payload", 3)
    assert entry_id == "1"
    assert q.items[0].payload == b"payload"
    assert await q.ping() is True
    q.available = False
    with pytest.raises(QueueUnavailableError):
        await q.publish("traces", b"x", 1)


@pytest.mark.integration
async def test_redis_stream_publish() -> None:
    stream = f"rca:test:{uuid.uuid4().hex[:8]}"
    q = RedisStreamQueue(REDIS_URL, stream=stream, max_backlog=1_000)
    raw = aioredis.from_url(REDIS_URL)
    try:
        if not await q.ping():
            pytest.skip("Redis not reachable; run `docker compose up -d`")
        entry_id = await q.publish("logs", b"\x00\x01binary", 2)
        entries: list[tuple[bytes, dict[bytes, bytes]]] = await raw.xrange(stream)  # type: ignore[assignment]
        [(got_id, fields)] = entries
        assert got_id.decode() == entry_id
        assert fields[b"kind"] == b"logs"
        assert fields[b"payload"] == b"\x00\x01binary"
        assert fields[b"item_count"] == b"2"
        assert int(fields[b"received_ns"]) > 0
    finally:
        await raw.delete(stream)
        await raw.aclose()
        await q.aclose()


@pytest.mark.integration
async def test_redis_unreachable_raises() -> None:
    q = RedisStreamQueue("redis://127.0.0.1:1/0", stream="x", connect_timeout_s=0.5)
    try:
        assert await q.ping() is False
        with pytest.raises(QueueUnavailableError):
            await q.publish("traces", b"x", 1)
    finally:
        await q.aclose()


def test_rejects_bad_kind() -> None:
    with pytest.raises(ValueError):
        InMemoryQueue().validate_kind("metrics")


@pytest.mark.integration
async def test_redis_backpressure_instead_of_trimming() -> None:
    stream = f"rca:test:{uuid.uuid4().hex[:8]}"
    q = RedisStreamQueue(REDIS_URL, stream=stream, max_backlog=2)
    raw = aioredis.from_url(REDIS_URL)
    try:
        if not await q.ping():
            pytest.skip("Redis not reachable; run `docker compose up -d`")
        await q.publish("traces", b"a", 1)
        await q.publish("traces", b"b", 1)
        with pytest.raises(QueueFullError):
            await q.publish("traces", b"c", 1)
        assert await raw.xlen(stream) == 2  # nothing dropped, nothing trimmed
    finally:
        await raw.delete(stream)
        await raw.aclose()
        await q.aclose()


def test_rejects_bad_backlog() -> None:
    with pytest.raises(ValueError):
        RedisStreamQueue(REDIS_URL, max_backlog=0)
