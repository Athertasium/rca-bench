"""Regression tests for the code-review findings on rag-qa."""

import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import psycopg
import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from rca_mock_llm.config import Fault
from rca_mock_llm.engine import MockEngine
from rca_rag_qa.chunking import Document, chunk_document
from rca_rag_qa.config import ConfigError, Settings
from rca_rag_qa.llm import LLMClient, _messages_json, _retry_after_s, _server_attributes
from rca_rag_qa.pipeline import RagPipeline
from rca_rag_qa.store import VectorStore, connect
from rca_rag_qa.telemetry import code_attributes


def _rate_limit(headers: dict[str, str]) -> openai.RateLimitError:
    response = httpx2.Response(429, headers=headers, request=httpx2.Request("POST", "http://x"))
    return openai.RateLimitError("rate limited", response=response, body=None)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after": "2"}, 2.0),
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "-3"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after-ms": "bogus", "retry-after": "1"}, 1.0),
        ({}, None),
    ],
)
def test_retry_after_is_sane(headers: dict[str, str], expected: float | None) -> None:
    assert _retry_after_s(_rate_limit(headers)) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost/v1", ("localhost", 80)),
        ("https://api.example.test/v1", ("api.example.test", 443)),
        ("http://127.0.0.1:8090/v1", ("127.0.0.1", 8090)),
    ],
)
def test_server_attributes(url: str, expected: tuple[str, int]) -> None:
    attrs = _server_attributes(url)
    assert (attrs["server.address"], attrs["server.port"]) == expected


@pytest.mark.parametrize("url", ["localhost:8090/v1", "ftp://x/v1", "http:///v1"])
def test_bad_base_url_rejected(url: str) -> None:
    with pytest.raises(ConfigError, match="http"):
        LLMClient(Settings(database_url="x", llm_base_url=url))


def test_content_truncation_keeps_valid_json() -> None:
    import json

    payload, cut = _messages_json([{"role": "user", "content": "x" * 10_000}])
    assert cut and len(json.loads(payload)[0]["content"]) == 4001
    assert _messages_json([{"role": "user", "content": "hi"}])[1] is False


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("RAG_MIN_SCORE", "nan"),
        ("RAG_MIN_SCORE", "1.5"),
        ("RAG_LLM_TIMEOUT_S", "0"),
        ("RAG_LLM_MAX_BACKOFF_S", "-1"),
        ("RAG_TEMPERATURE", "inf"),
    ],
)
def test_float_settings_validated(monkeypatch: pytest.MonkeyPatch, var: str, value: str) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://x/y")
    monkeypatch.setenv(var, value)
    with pytest.raises(ConfigError, match="finite number"):
        Settings.from_env()


def test_heading_with_body_in_same_block_keeps_body() -> None:
    doc = Document("d", "# Title\nTwo years from delivery.\n\n## Sub\n\nMore.")
    assert [c.text for c in chunk_document(doc, 300)] == ["Two years from delivery.\n\nMore."]


def test_code_line_is_the_def_line() -> None:
    attrs = code_attributes(RagPipeline.retrieve)
    path = Path(__file__).resolve().parents[1] / "src" / "rca_rag_qa" / "pipeline.py"
    line = path.read_text(encoding="utf-8").splitlines()[int(attrs["code.line.number"]) - 1]
    assert line.lstrip().startswith("def retrieve(")


def test_embedding_dimension_mismatch_is_an_error(spans: Any) -> None:
    class WrongDims:
        def create(self, **_: Any) -> Any:
            data = [SimpleNamespace(index=0, embedding=[0.1] * 8)]
            return SimpleNamespace(model="m", usage=None, data=data)

    fake: Any = SimpleNamespace(embeddings=WrongDims(), close=lambda: None)
    llm = LLMClient(Settings(database_url="x", llm_max_retries=0), client=fake)
    with pytest.raises(ValueError, match="256-dim"):
        llm.embed(["x"])
    (span,) = spans.by_name()["embeddings mock-embed"]
    assert span.attributes["gen_ai.embeddings.dimension.count"] == 8
    assert span.status.status_code is StatusCode.ERROR
    assert llm.embed([]) == []  # no request for nothing


@pytest.mark.integration
def test_retry_log_lands_on_the_attempt_span(
    settings: Settings, mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    seen: list[tuple[str, str]] = []

    class SpanNameHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append((record.getMessage(), getattr(trace.get_current_span(), "name", "")))

    mock_llm[1].replace_faults((Fault(id="rl", endpoint="chat", times=1, status=429),))
    handler = SpanNameHandler(level=logging.WARNING)
    logging.getLogger("rca_rag_qa").addHandler(handler)
    try:
        LLMClient(settings).chat([{"role": "user", "content": "hi"}])
    finally:
        logging.getLogger("rca_rag_qa").removeHandler(handler)
    ((message, span_name),) = seen
    assert "retrying" in message and span_name == "chat mock-model"
    first: Any = spans.by_name()["chat mock-model"][0].attributes
    assert first["rag.llm.will_retry"] is True and first["rag.llm.retry_delay_s"] >= 0
    (event,) = spans.by_name()["chat mock-model"][0].events
    assert event.attributes["exception.escaped"] == "False"


@pytest.mark.integration
def test_final_failure_is_escaped(settings: Settings, spans: Any) -> None:
    with pytest.raises(openai.NotFoundError):
        LLMClient(replace(settings, chat_model="gpt-typo")).chat([{"role": "user", "content": "x"}])
    (span,) = spans.by_name()["chat gpt-typo"]
    assert span.attributes["rag.llm.will_retry"] is False
    assert span.events[0].attributes["exception.escaped"] == "True"


@pytest.mark.integration
def test_empty_and_removed_documents(settings: Settings, tmp_path: Path, spans: Any) -> None:
    (tmp_path / "a.md").write_text("Alpha text about robots.", encoding="utf-8")
    (tmp_path / "b.md").write_text("Beta text about batteries.", encoding="utf-8")
    llm = LLMClient(settings)
    with connect(settings.database_url) as conn:
        pipeline = RagPipeline(settings, llm, VectorStore(conn, settings.embed_dim))
        assert pipeline.ingest(tmp_path).chunks == 2
        (tmp_path / "a.md").write_text("# Only a heading\n", encoding="utf-8")  # now empty
        (tmp_path / "b.md").unlink()  # removed from the corpus
        (tmp_path / "c.md").write_text("Gamma.", encoding="utf-8")
        report = pipeline.ingest(tmp_path)
        assert (report.documents, report.chunks) == (2, 1)
        assert pipeline.store.count() == 1  # a's old chunk and all of b are gone
    llm.close()
    docs = [s.attributes["rag.doc_id"] for s in spans.by_name()["rag.ingest_document"]]
    assert docs == ["a", "b", "a", "c"]


@pytest.mark.integration
def test_empty_index_warning(
    settings: Settings, caplog: pytest.LogCaptureFixture, spans: Any
) -> None:
    llm = LLMClient(settings)
    with connect(settings.database_url) as conn:
        store = VectorStore(conn, settings.embed_dim)
        store.ensure_schema()
        with caplog.at_level(logging.WARNING, logger="rca_rag_qa"):
            RagPipeline(settings, llm, store).retrieve("anything")
    llm.close()
    assert "the index is empty" in caplog.text


@pytest.mark.integration
def test_db_errors_and_connect_are_traced(pg_dsn: str, spans: Any) -> None:
    with pytest.raises(psycopg.OperationalError):
        connect(pg_dsn.replace("rca_rag_test_", "no_such_db_"))
    (span,) = spans.by_name()["connect postgresql"]
    assert span.status.status_code is StatusCode.ERROR
    # libpq connection failures carry no SQLSTATE: the exception class is the error.type
    assert span.attributes["error.type"] == "OperationalError"
    assert span.attributes["db.namespace"].startswith("no_such_db_")
    with connect(pg_dsn) as conn:
        store = VectorStore(conn, 8)
        with pytest.raises(psycopg.errors.UndefinedTable):
            store.search([0.0] * 8, 3)  # schema not created yet
    (select,) = spans.by_name()["SELECT rag_qa.chunks"]
    assert select.attributes["error.type"] == "42P01"


def test_multi_citations_parsed() -> None:
    pipeline = RagPipeline(Settings(database_url="x"), None, None)  # type: ignore[arg-type]
    answer = pipeline.check_citations("q", "See [a#0, b#1] and [c#2; a#0] [not a cite].", [])
    assert answer.invalid_citations == ("a#0", "b#1", "c#2")
