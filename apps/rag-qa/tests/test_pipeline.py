"""Integration: real mock-llm server + throwaway pgvector DB; spans captured in memory."""

import json
import logging
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import psycopg
import pytest
from opentelemetry.trace import StatusCode

from rca_mock_llm.config import Fault, Malformed
from rca_mock_llm.engine import MockEngine
from rca_rag_qa.config import Settings
from rca_rag_qa.llm import LLMClient
from rca_rag_qa.pipeline import RagPipeline
from rca_rag_qa.store import VectorStore

pytestmark = pytest.mark.integration


@pytest.fixture
def pipeline(settings: Settings) -> Iterator[RagPipeline]:
    llm = LLMClient(settings)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        yield RagPipeline(settings, llm, VectorStore(conn, settings.embed_dim))
    llm.close()


@pytest.fixture
def ingested(pipeline: RagPipeline, spans: Any) -> RagPipeline:
    pipeline.ingest()
    spans.clear()
    return pipeline


def test_ingest_is_idempotent(pipeline: RagPipeline, spans: Any) -> None:
    report = pipeline.ingest()
    assert (report.documents, report.chunks) == (4, 9)
    assert pipeline.ingest() == report
    assert pipeline.store.count() == 9
    names = spans.by_name()
    root = names["rag.ingest"][0]
    assert root.attributes is not None and root.attributes["rag.chunks"] == 9
    assert len(names["embeddings mock-embed"]) == 8  # one call per document, twice
    assert "INSERT rag_qa.chunks" in names and "CREATE rag_qa.chunks" in names


@pytest.mark.parametrize(
    ("question", "expected_citation"),
    [
        ("How long is the warranty on a Lumen robot?", "warranty#0"),
        ("What does the warranty not cover?", "warranty#1"),
        ("How long does the battery last on one charge?", "battery#0"),
        ("Can I return a robot within 30 days for a refund?", "returns#0"),
        ("When do orders ship from the warehouse?", "shipping#0"),
    ],
)
def test_answers_with_valid_citations(
    ingested: RagPipeline, question: str, expected_citation: str
) -> None:
    answer = ingested.answer(question)
    assert answer.citations == (expected_citation,)
    assert answer.invalid_citations == ()
    assert expected_citation in {c.chunk_id for c in answer.context}


def test_answer_span_tree(ingested: RagPipeline, spans: Any) -> None:
    ingested.answer("How long is the warranty on a Lumen robot?")
    finished = spans.get_finished_spans()
    names = spans.by_name()
    root = names["rag.answer"][0]
    assert root.parent is None
    trace_ids = {s.context.trace_id for s in finished if s.context is not None}
    assert len(trace_ids) == 1
    parent_of = {
        s.name: next(p.name for p in finished if s.parent and p.context.span_id == s.parent.span_id)
        for s in finished
        if s.parent is not None
    }
    assert parent_of["rag.retrieve"] == "rag.answer"
    assert parent_of["embeddings mock-embed"] == "rag.retrieve"
    assert parent_of["SELECT rag_qa.chunks"] == "rag.retrieve"
    assert parent_of["rag.build_prompt"] == "rag.answer"
    assert parent_of["chat mock-model"] == "rag.answer"
    assert parent_of["rag.check_citations"] == "rag.answer"

    chat: Any = names["chat mock-model"][0].attributes
    assert chat["gen_ai.operation.name"] == "chat"
    assert chat["gen_ai.provider.name"] == "openai"
    assert chat["gen_ai.request.model"] == "mock-model"
    assert chat["gen_ai.response.id"].startswith("chatcmpl-")
    assert chat["gen_ai.usage.input_tokens"] > 0 and chat["gen_ai.usage.output_tokens"] > 0
    assert chat["gen_ai.response.finish_reasons"] == ("stop",)
    assert chat["server.address"] == "127.0.0.1"
    assert "warranty#0" in json.loads(chat["gen_ai.input.messages"])[1]["content"]
    assert "[warranty#0]" in json.loads(chat["gen_ai.output.messages"])[0]["content"]
    assert chat["code.file.path"] == "apps/rag-qa/src/rca_rag_qa/llm.py"
    assert chat["code.function.name"] == "rca_rag_qa.llm.LLMClient.chat"

    retrieve: Any = names["rag.retrieve"][0].attributes
    assert retrieve["code.file.path"] == "apps/rag-qa/src/rca_rag_qa/pipeline.py"
    assert retrieve["code.function.name"] == "rca_rag_qa.pipeline.RagPipeline.retrieve"
    assert retrieve["rag.retrieved_count"] >= 1 and retrieve["rag.best_score"] > 0.2
    db: Any = names["SELECT rag_qa.chunks"][0].attributes
    assert db["db.system.name"] == "postgresql" and db["db.operation.name"] == "SELECT"
    assert all(s.status.status_code is not StatusCode.ERROR for s in finished)


def test_capture_content_off(settings: Settings, spans: Any) -> None:
    llm = LLMClient(replace(settings, capture_content=False))
    llm.chat([{"role": "user", "content": "hi"}])
    attrs: Any = spans.by_name()["chat mock-model"][0].attributes
    assert "gen_ai.input.messages" not in attrs and "gen_ai.output.messages" not in attrs


def test_empty_retrieval_is_silent(
    ingested: RagPipeline, spans: Any, caplog: pytest.LogCaptureFixture
) -> None:
    strict = RagPipeline(replace(ingested.settings, min_score=0.99), ingested.llm, ingested.store)
    with caplog.at_level(logging.WARNING, logger="rca_rag_qa"):
        answer = strict.answer("How long is the warranty on a Lumen robot?")
    assert answer.context == () and answer.citations == ()
    # The (mock) model still cites a source it was never shown: flagged, not raised.
    assert answer.invalid_citations == ("warranty#0",)
    assert "no chunk reached min_score" in caplog.text
    assert "not in the context: warranty#0" in caplog.text
    retrieve: Any = spans.by_name()["rag.retrieve"][0].attributes
    assert retrieve["rag.retrieved_count"] == 0 and retrieve["rag.candidates_count"] == 3
    root = spans.by_name()["rag.answer"][0]
    assert root.status.status_code is StatusCode.UNSET  # silent: no error anywhere


def test_invalid_citations_flagged(ingested: RagPipeline, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="rca_rag_qa"):
        answer = ingested.check_citations("q", "See [warranty#0] and [manual#7].", [])
    assert answer.invalid_citations == ("warranty#0", "manual#7")
    assert "not in the context" in caplog.text


def test_rate_limit_retried_with_attempt_spans(
    settings: Settings, mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    mock_llm[1].replace_faults(
        (Fault(id="rl", endpoint="chat", times=2, status=429, retry_after_s=0.01),)
    )
    llm = LLMClient(settings)
    result = llm.chat([{"role": "user", "content": "hi"}])
    assert result.content
    attempts = spans.by_name()["chat mock-model"]
    assert [s.attributes["rag.llm.attempt"] for s in attempts] == [1, 2, 3]
    failed: Any = attempts[0].attributes
    assert failed["error.type"] == "429" and failed["http.response.status_code"] == 429
    assert attempts[0].status.status_code is StatusCode.ERROR
    assert attempts[0].events[0].name == "exception"
    assert attempts[2].status.status_code is StatusCode.UNSET


def test_non_retryable_error_raises(settings: Settings, spans: Any) -> None:
    import openai

    llm = LLMClient(replace(settings, chat_model="gpt-typo"))
    with pytest.raises(openai.NotFoundError):
        llm.chat([{"role": "user", "content": "hi"}])
    (span,) = spans.by_name()["chat gpt-typo"]
    attrs: Any = span.attributes
    assert attrs["error.type"] == "404" and span.status.status_code is StatusCode.ERROR


def test_retries_exhausted(
    settings: Settings, mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    import openai

    mock_llm[1].replace_faults((Fault(id="down", endpoint="embeddings", status=503),))
    with pytest.raises(openai.InternalServerError):
        LLMClient(settings).embed(["x"])
    assert len(spans.by_name()["embeddings mock-embed"]) == 3


def test_timeout_and_malformed(
    settings: Settings, mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    import openai

    mock_llm[1].replace_faults((Fault(id="slow", endpoint="chat", delay_ms=1500),))
    fast = LLMClient(replace(settings, llm_timeout_s=0.2, llm_max_retries=0))
    with pytest.raises(openai.APITimeoutError):
        fast.chat([{"role": "user", "content": "hi"}])
    attrs: Any = spans.by_name()["chat mock-model"][0].attributes
    assert attrs["error.type"] == "APITimeoutError"
    mock_llm[1].replace_faults((Fault(id="bad", malformed=Malformed.INVALID_BODY),))
    with pytest.raises(Exception):  # noqa: B017 - SDK raises a parse error
        LLMClient(replace(settings, llm_max_retries=0)).chat([{"role": "user", "content": "hi"}])


def test_dimension_mismatch_is_explained(pipeline: RagPipeline) -> None:
    pipeline.store.ensure_schema()
    with pytest.raises(RuntimeError, match="expected vector\\(64\\)"):
        VectorStore(pipeline.store.conn, 64).ensure_schema()


def test_mismatched_vectors_rejected(pipeline: RagPipeline) -> None:
    with pytest.raises(ValueError, match="2 vectors"):
        pipeline.store.replace_document("d", [], [[0.0], [0.0]])


def test_empty_question_and_corpus(pipeline: RagPipeline, tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="empty"):
        pipeline.answer("   ")
    with pytest.raises(FileNotFoundError):
        pipeline.ingest(tmp_path)
