import threading
import time
from typing import Any

import psycopg
import pytest
import redis

from rca_collector.worker.main import WorkerSettings, run

from .conftest import REDIS_URL
from .otlp_factory import span, traces_request


def test_settings_require_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit):
        WorkerSettings.from_env()


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://x/y")
    monkeypatch.setenv("OTLP_STREAM", "s")
    monkeypatch.setenv("WORKER_NAME", "w9")
    s = WorkerSettings.from_env()
    assert (s.database_url, s.stream, s.consumer, s.group) == (
        "postgresql://x/y",
        "s",
        "w9",
        "rca-workers",
    )


@pytest.mark.integration
def test_run_loop_processes_until_stopped(migrated_dsn: str, stream_name: str) -> None:
    rds = redis.Redis.from_url(REDIS_URL)
    payload = traces_request(span()).SerializeToString()
    rds.xadd(stream_name, {"kind": "traces", "payload": payload, "item_count": 1, "received_ns": 1})
    stop = threading.Event()
    settings = WorkerSettings(
        database_url=migrated_dsn, redis_url=REDIS_URL, stream=stream_name, consumer="t"
    )
    worker = threading.Thread(target=run, args=(settings, stop), daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + 15
        with psycopg.connect(migrated_dsn) as db:
            while time.monotonic() < deadline:
                row = db.execute("SELECT count(*) FROM spans").fetchone()
                if row and row[0] == 1:
                    break
                time.sleep(0.1)
            else:
                pytest.fail("worker did not ingest the span")
    finally:
        stop.set()
        worker.join(timeout=10)
        rds.close()
    assert not worker.is_alive()


@pytest.mark.integration
def test_run_loop_backs_off_on_transient_errors(
    stream_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[float] = []
    stop = threading.Event()

    def refuse(*_: Any, **__: Any) -> Any:
        attempts.append(time.monotonic())
        if len(attempts) >= 2:
            stop.set()
        raise psycopg.OperationalError("db down")

    monkeypatch.setattr("rca_collector.worker.main.psycopg.connect", refuse)
    monkeypatch.setattr("rca_collector.worker.main._MAX_BACKOFF_S", 0.05)
    settings = WorkerSettings(
        database_url="postgresql://unused/x", redis_url=REDIS_URL, stream=stream_name
    )
    run(settings, stop)  # returns once stop is set; must not raise
    assert len(attempts) == 2


@pytest.mark.integration
def test_run_loop_survives_redis_response_errors(
    migrated_dsn: str, stream_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """e.g. NOGROUP after the stream is deleted: back off, recreate the group, carry on."""
    from rca_collector.worker.consumer import StreamConsumer

    real_run_once = StreamConsumer.run_once
    calls: list[int] = []
    stop = threading.Event()

    def flaky(self: StreamConsumer) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise redis.ResponseError("NOGROUP No such key or consumer group")
        if len(calls) >= 3:
            stop.set()
        return real_run_once(self)

    monkeypatch.setattr(StreamConsumer, "run_once", flaky)
    monkeypatch.setattr("rca_collector.worker.main._MAX_BACKOFF_S", 0.05)
    settings = WorkerSettings(database_url=migrated_dsn, redis_url=REDIS_URL, stream=stream_name)
    run(settings, stop)
    assert len(calls) >= 3
