"""Run the ingest worker:  uv run rca-worker   (env: DATABASE_URL, REDIS_URL, OTLP_STREAM)."""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
from dataclasses import dataclass
from types import FrameType

import psycopg
import redis

from rca_collector.queue import DEFAULT_STREAM
from rca_collector.worker.consumer import ConsumerConfig, StreamConsumer

log = logging.getLogger("rca_collector.worker")

_MAX_BACKOFF_S = 30.0


@dataclass(frozen=True)
class WorkerSettings:
    database_url: str
    redis_url: str = "redis://localhost:6379/0"
    stream: str = DEFAULT_STREAM
    group: str = "rca-workers"
    consumer: str = f"{socket.gethostname()}-{os.getpid()}"
    batch_size: int = 50

    @classmethod
    def from_env(cls) -> WorkerSettings:
        dsn = os.environ.get("DATABASE_URL", "").strip()
        if not dsn:
            raise SystemExit("DATABASE_URL is required")
        d = cls(database_url=dsn)
        return cls(
            database_url=dsn,
            redis_url=os.environ.get("REDIS_URL", d.redis_url),
            stream=os.environ.get("OTLP_STREAM", d.stream),
            group=os.environ.get("WORKER_GROUP", d.group),
            consumer=os.environ.get("WORKER_NAME", d.consumer),
        )


def run(settings: WorkerSettings, stop: threading.Event) -> None:
    rds = redis.Redis.from_url(settings.redis_url, socket_timeout=10)
    cfg = ConsumerConfig(
        stream=settings.stream,
        consumer=settings.consumer,
        group=settings.group,
        batch_size=settings.batch_size,
    )
    backoff = 1.0
    conn: psycopg.Connection[tuple[object, ...]] | None = None
    try:
        while not stop.is_set():
            try:
                if conn is None or conn.closed:
                    conn = psycopg.connect(
                        settings.database_url, autocommit=True, connect_timeout=5
                    )
                consumer = StreamConsumer(rds, conn, cfg)
                consumer.ensure_group()  # re-run after errors, e.g. NOGROUP once the stream is gone
                while not stop.is_set():
                    result = consumer.run_once()
                    backoff = 1.0
                    if result.entries:
                        log.info("processed %s", result)
            except (psycopg.OperationalError, redis.RedisError) as err:
                log.warning("transient failure (%s); retrying in %.0fs", err, backoff)
            except Exception:
                # Unexpected (e.g. missing table, permissions, a bug): keep the worker alive.
                # Pending entries are retried and dead-lettered once they exceed max_deliveries.
                log.exception("worker iteration failed; retrying in %.0fs", backoff)
            else:
                continue
            if conn is not None and (conn.closed or conn.broken):
                conn.close()
                conn = None
            stop.wait(backoff)
            backoff = min(backoff * 2, _MAX_BACKOFF_S)
    finally:
        if conn is not None:
            conn.close()
        rds.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = WorkerSettings.from_env()
    stop = threading.Event()

    def _stop(signum: int, _frame: FrameType | None) -> None:
        log.info("signal %d received, finishing current batch", signum)
        stop.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    log.info(
        "worker %s consuming %s (group %s)", settings.consumer, settings.stream, settings.group
    )
    started = time.monotonic()
    run(settings, stop)
    log.info("worker stopped after %.0fs", time.monotonic() - started)


if __name__ == "__main__":
    main()
