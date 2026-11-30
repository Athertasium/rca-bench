import pytest

from rca_collector.settings import CollectorSettings

_VARS = (
    "REDIS_URL",
    "OTLP_STREAM",
    "OTLP_MAX_BACKLOG",
    "COLLECTOR_MAX_CONCURRENT_DECODES",
    "COLLECTOR_LIMIT_CONCURRENCY",
    "COLLECTOR_MAX_BODY_BYTES",
    "COLLECTOR_MAX_DECOMPRESSED_BYTES",
    "COLLECTOR_HOST",
    "COLLECTOR_PORT",
    "COLLECTOR_RETRY_AFTER_S",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for v in _VARS:
        monkeypatch.delenv(v, raising=False)


def test_defaults_bind_localhost() -> None:
    s = CollectorSettings.from_env()
    assert s == CollectorSettings()
    assert (s.host, s.port) == ("127.0.0.1", 4318)


def test_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://r:6379/1")
    monkeypatch.setenv("OTLP_STREAM", "s")
    monkeypatch.setenv("COLLECTOR_PORT", "14318")
    monkeypatch.setenv("COLLECTOR_MAX_BODY_BYTES", "100")
    s = CollectorSettings.from_env()
    assert (s.redis_url, s.stream, s.port, s.max_body_bytes) == (
        "redis://r:6379/1",
        "s",
        14318,
        100,
    )


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_rejects_bad_ints(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("COLLECTOR_PORT", value)
    with pytest.raises(ValueError, match="COLLECTOR_PORT"):
        CollectorSettings.from_env()
