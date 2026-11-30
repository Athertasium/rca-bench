"""Pure units: config, chunking, prompt building, code attributes."""

from pathlib import Path

import pytest

from rca_rag_qa.chunking import Document, chunk_document, load_documents
from rca_rag_qa.config import DEFAULT_CORPUS, ConfigError, Settings
from rca_rag_qa.pipeline import SYSTEM_PROMPT, build_messages
from rca_rag_qa.store import RetrievedChunk, _vector
from rca_rag_qa.telemetry import code_attributes, repo_path

_ENV = (
    "RAG_DATABASE_URL",
    "DATABASE_URL",
    "MOCK_LLM_URL",
    "RAG_LLM_BASE_URL",
    "RAG_TOP_K",
    "RAG_MIN_SCORE",
    "RAG_CAPTURE_CONTENT",
    "RAG_LLM_MAX_RETRIES",
    "RAG_CHUNK_SIZE",
    "RAG_CHAT_MODEL",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for var in _ENV:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_settings_defaults_and_overrides(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("DATABASE_URL", "postgresql://x/y")
    clean_env.setenv("MOCK_LLM_URL", "http://mock:9000/")
    s = Settings.from_env()
    assert s.database_url == "postgresql://x/y"
    assert s.llm_base_url == "http://mock:9000/v1"
    assert (s.chat_model, s.top_k, s.capture_content) == ("mock-model", 3, True)
    clean_env.setenv("RAG_DATABASE_URL", "postgresql://rag/db")
    clean_env.setenv("RAG_TOP_K", "5")
    clean_env.setenv("RAG_MIN_SCORE", "0.5")
    clean_env.setenv("RAG_CAPTURE_CONTENT", "off")
    clean_env.setenv("RAG_LLM_MAX_RETRIES", "0")
    clean_env.setenv("RAG_CHAT_MODEL", "gpt-x")
    s = Settings.from_env()
    assert (s.database_url, s.top_k, s.min_score) == ("postgresql://rag/db", 5, 0.5)
    assert (s.capture_content, s.llm_max_retries, s.chat_model) == (False, 0, "gpt-x")


@pytest.mark.parametrize(
    ("var", "value", "error"),
    [
        ("RAG_TOP_K", "x", "not an integer"),
        ("RAG_TOP_K", "0", ">= 1"),
        ("RAG_CHUNK_SIZE", "10", ">= 50"),
        ("RAG_MIN_SCORE", "high", "not a number"),
        ("RAG_CAPTURE_CONTENT", "maybe", "not a boolean"),
    ],
)
def test_settings_validation(
    clean_env: pytest.MonkeyPatch, var: str, value: str, error: str
) -> None:
    clean_env.setenv("DATABASE_URL", "postgresql://x/y")
    clean_env.setenv(var, value)
    with pytest.raises(ConfigError, match=error):
        Settings.from_env()


def test_settings_need_a_database(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigError, match="DATABASE_URL"):
        Settings.from_env()


def test_corpus_loads_with_stable_ids() -> None:
    docs = load_documents(DEFAULT_CORPUS)
    assert [d.doc_id for d in docs] == ["battery", "returns", "shipping", "warranty"]
    chunks = chunk_document(docs[-1], 300)
    assert [c.chunk_id for c in chunks] == ["warranty#0", "warranty#1", "warranty#2"]
    assert all(len(c.text) <= 300 for c in chunks)
    assert not any(c.text.startswith("#") for c in chunks)  # headings dropped
    assert chunks == chunk_document(docs[-1], 300)  # deterministic


def test_chunking_packs_and_splits() -> None:
    doc = Document("d", "# T\n\none.\n\ntwo.\n\n" + "A long sentence. " * 10)
    chunks = chunk_document(doc, 60)
    assert chunks[0].text.startswith("one.\n\ntwo.\n\nA long sentence.")
    assert all(len(c.text) <= 60 for c in chunks)
    assert "".join(c.text for c in chunks).count("A long sentence.") == 10


def test_chunking_hard_cuts_huge_words() -> None:
    chunks = chunk_document(Document("d", "x" * 130), 50)
    assert [len(c.text) for c in chunks] == [50, 50, 30]
    assert chunks[0].sha256 != chunks[2].sha256


def test_load_documents_ignores_other_files(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("hello", encoding="utf-8")
    (tmp_path / "b.txt").write_text("nope", encoding="utf-8")
    assert [d.doc_id for d in load_documents(tmp_path)] == ["a"]


def test_build_messages() -> None:
    ctx = [RetrievedChunk("warranty#0", "warranty", "Two years.", 0.9)]
    system, user = build_messages("How long?", ctx)
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert user["content"] == "Context:\n[warranty#0] Two years.\n\nQuestion: How long?"
    assert "(no context)" in build_messages("q", [])[1]["content"]


def test_vector_literal() -> None:
    assert _vector([0.5, 1, -0.25]) == "[0.5,1.0,-0.25]"


def test_code_attributes_are_repo_relative() -> None:
    attrs = code_attributes(build_messages)
    assert attrs["code.file.path"] == "apps/rag-qa/src/rca_rag_qa/pipeline.py"
    assert attrs["code.function.name"] == "rca_rag_qa.pipeline.build_messages"
    assert isinstance(attrs["code.line.number"], int) and attrs["code.line.number"] > 1
    assert repo_path("/elsewhere/x.py").endswith("elsewhere/x.py")
