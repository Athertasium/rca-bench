"""Hand-off between the HTTP receiver and the ingest worker.

Each accepted export becomes one Redis stream entry holding the *validated*
OTLP request as protobuf bytes; normalisation happens in the worker so the
receiver stays fast.

Entry fields (redis-py returns keys/values as bytes): kind (b"traces"|b"logs"),
payload (serialized ExportTraceServiceRequest / ExportLogsServiceRequest),
item_count and received_ns (ASCII integers).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal, Protocol, cast, get_args

import redis.asyncio as aioredis
from redis.exceptions import RedisError

Kind = Literal["traces", "logs"]
DEFAULT_STREAM = "rca:otlp"


class QueueUnavailableError(Exception):
    """The queue cannot accept data right now (HTTP 503, retryable)."""


class QueueFullError(QueueUnavailableError):
    """Backlog at its high-water mark: push back on clients instead of dropping data."""


@dataclass(frozen=True)
class QueueItem:
    kind: Kind
    payload: bytes
    item_count: int
    received_ns: int


class IngestQueue(Protocol):
    async def publish(self, kind: Kind, payload: bytes, item_count: int) -> str: ...

    async def ping(self) -> bool: ...

    async def aclose(self) -> None: ...


class _KindCheck:
    @staticmethod
    def validate_kind(kind: str) -> Kind:
        if kind not in get_args(Kind):
            raise ValueError(f"unknown queue item kind {kind!r}")
        return cast(Kind, kind)


class InMemoryQueue(_KindCheck):
    """Test double. Set `available = False` to simulate an outage."""

    def __init__(self) -> None:
        self._items: list[QueueItem] = []
        self.available = True

    @property
    def items(self) -> tuple[QueueItem, ...]:
        return tuple(self._items)

    async def publish(self, kind: Kind, payload: bytes, item_count: int) -> str:
        if not self.available:
            raise QueueUnavailableError("in-memory queue marked unavailable")
        self._items.append(QueueItem(self.validate_kind(kind), payload, item_count, time.time_ns()))
        return str(len(self._items))

    async def ping(self) -> bool:
        return self.available

    async def aclose(self) -> None:
        return None


class RedisStreamQueue(_KindCheck):
    def __init__(
        self,
        url: str,
        *,
        stream: str = DEFAULT_STREAM,
        max_backlog: int = 10_000,
        connect_timeout_s: float = 2.0,
    ) -> None:
        # No MAXLEN trimming: trimming silently drops entries the worker has not
        # read yet. Instead publish() refuses (-> HTTP 503, client retries) once the
        # stream holds `max_backlog` entries. The worker must XDEL entries after it
        # has committed and acked them, otherwise XLEN only ever grows.
        if max_backlog <= 0:
            raise ValueError("max_backlog must be positive")
        self.stream = stream
        self.max_backlog = max_backlog
        self._redis = aioredis.from_url(
            url, socket_connect_timeout=connect_timeout_s, socket_timeout=connect_timeout_s
        )

    async def publish(self, kind: Kind, payload: bytes, item_count: int) -> str:
        fields: dict[str | bytes, str | bytes | int] = {
            "kind": self.validate_kind(kind),
            "payload": payload,
            "item_count": item_count,
            "received_ns": time.time_ns(),
        }
        try:
            # Soft limit: concurrent publishers may overshoot by a few entries.
            backlog = await self._redis.xlen(self.stream)
            if backlog >= self.max_backlog:
                raise QueueFullError(
                    f"stream {self.stream} backlog {backlog} >= {self.max_backlog}"
                )
            entry_id = await self._redis.xadd(self.stream, fields)  # type: ignore[arg-type]
        except (RedisError, OSError) as err:
            raise QueueUnavailableError(f"redis unavailable: {err}") from err
        return entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except (RedisError, OSError):
            return False

    async def aclose(self) -> None:
        await self._redis.aclose()
