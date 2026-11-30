"""Collector configuration from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from rca_collector.queue import DEFAULT_STREAM

MIB = 1024 * 1024


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as err:
        raise ValueError(f"{name}={raw!r} is not an integer") from err
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class CollectorSettings:
    redis_url: str = "redis://localhost:6379/0"
    stream: str = DEFAULT_STREAM
    max_backlog: int = 10_000  # stream entries before the receiver answers 503
    max_body_bytes: int = 4 * MIB
    max_decompressed_bytes: int = 16 * MIB
    max_concurrent_decodes: int = 4  # CPU-heavy decode work runs in threads, bounded
    limit_concurrency: int = 64  # uvicorn: max open connections before 503
    host: str = "127.0.0.1"  # set COLLECTOR_HOST=0.0.0.0 to expose beyond localhost
    port: int = 4318
    retry_after_s: int = 5

    @classmethod
    def from_env(cls) -> CollectorSettings:
        d = cls()
        return cls(
            redis_url=os.environ.get("REDIS_URL", d.redis_url),
            stream=os.environ.get("OTLP_STREAM", d.stream),
            max_backlog=_int_env("OTLP_MAX_BACKLOG", d.max_backlog),
            max_body_bytes=_int_env("COLLECTOR_MAX_BODY_BYTES", d.max_body_bytes),
            max_decompressed_bytes=_int_env(
                "COLLECTOR_MAX_DECOMPRESSED_BYTES", d.max_decompressed_bytes
            ),
            host=os.environ.get("COLLECTOR_HOST", d.host),
            port=_int_env("COLLECTOR_PORT", d.port),
            max_concurrent_decodes=_int_env(
                "COLLECTOR_MAX_CONCURRENT_DECODES", d.max_concurrent_decodes
            ),
            limit_concurrency=_int_env("COLLECTOR_LIMIT_CONCURRENCY", d.limit_concurrency),
            retry_after_s=_int_env("COLLECTOR_RETRY_AFTER_S", d.retry_after_s),
        )
