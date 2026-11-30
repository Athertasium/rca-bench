"""The RAG pipeline: ingest (chunk -> embed -> store) and answer (embed -> retrieve ->
prompt -> chat -> citations)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from opentelemetry import trace

from rca_rag_qa.chunking import Document, chunk_document, load_documents
from rca_rag_qa.config import Settings
from rca_rag_qa.llm import LLMClient
from rca_rag_qa.store import RetrievedChunk, VectorStore
from rca_rag_qa.telemetry import traced

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are the support assistant of Lumen Robotics. Answer the question using only "
    "the context below. Cite every fact with its source id in square brackets, for "
    "example [warranty#0]. If the context does not contain the answer, say that you "
    "don't know."
)
_BRACKETS = re.compile(r"\[([^\[\]]+)\]")  # [a#0] and multi-cites like [a#0, b#1]
_CHUNK_ID = re.compile(r"[A-Za-z0-9_.-]+#\d+")


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: tuple[str, ...]  # cited chunk ids that were in the context
    invalid_citations: tuple[str, ...]  # cited ids the model was never shown
    context: tuple[RetrievedChunk, ...] = field(default=())


class RagPipeline:
    def __init__(self, settings: Settings, llm: LLMClient, store: VectorStore) -> None:
        self.settings = settings
        self.llm = llm
        self.store = store

    @traced("rag.ingest")
    def ingest(self, corpus_dir: Path | None = None) -> IngestReport:
        directory = corpus_dir or self.settings.corpus_dir
        documents = load_documents(directory)
        if not documents:
            raise FileNotFoundError(f"no *.md documents in {directory}")
        self.store.ensure_schema()
        span = trace.get_current_span()
        span.set_attribute("rag.documents_found", len(documents))
        total = done = 0
        for doc in documents:
            total += self._ingest_document(doc)
            done += 1
            span.set_attribute("rag.documents", done)  # progress survives a failure
            span.set_attribute("rag.chunks", total)
        removed = self.store.delete_other_documents([d.doc_id for d in documents])
        if removed:
            log.info("removed %d chunks of documents no longer in the corpus", removed)
        log.info("ingested %d documents as %d chunks", done, total)
        return IngestReport(done, total)

    @traced("rag.ingest_document")
    def _ingest_document(self, doc: Document) -> int:
        """Chunk, embed and store one document; returns its chunk count."""
        span = trace.get_current_span()
        span.set_attribute("rag.doc_id", doc.doc_id)
        chunks = chunk_document(doc, self.settings.chunk_size)
        span.set_attribute("rag.chunk_count", len(chunks))
        if not chunks:
            log.warning("document %s has no content; its old chunks are removed", doc.doc_id)
        vectors = self.llm.embed([c.text for c in chunks])
        self.store.replace_document(doc.doc_id, chunks, vectors)
        return len(chunks)

    @traced("rag.answer")
    def answer(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        if self.settings.capture_content:
            trace.get_current_span().set_attribute("rag.question", question[:500])
        log.info("answering question (%d chars)", len(question))
        context = self.retrieve(question)
        messages = build_messages(question, context)
        completion = self.llm.chat(messages)
        return self.check_citations(question, completion.content, context)

    @traced("rag.retrieve")
    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Top-k chunks whose similarity reaches ``min_score``."""
        (query_vector,) = self.llm.embed([question])
        candidates = self.store.search(query_vector, self.settings.top_k)
        kept = [c for c in candidates if c.score >= self.settings.min_score]
        span = trace.get_current_span()
        span.set_attribute("rag.top_k", self.settings.top_k)
        span.set_attribute("rag.min_score", self.settings.min_score)
        span.set_attribute("rag.candidates_count", len(candidates))
        span.set_attribute("rag.retrieved_count", len(kept))
        span.set_attribute("rag.retrieved_ids", [c.chunk_id for c in kept])
        if candidates:
            span.set_attribute("rag.best_score", round(candidates[0].score, 4))
        if not candidates:
            log.warning("the index is empty; answering without context")
        elif not kept:
            # Deliberately not an error: the pipeline answers anyway (silent failure).
            log.warning(
                "no chunk reached min_score %.2f (%d candidates); answering without context",
                self.settings.min_score,
                len(candidates),
            )
        return kept

    @traced("rag.check_citations")
    def check_citations(self, question: str, text: str, context: list[RetrievedChunk]) -> Answer:
        shown = {c.chunk_id for c in context}
        found = (_CHUNK_ID.findall(group) for group in _BRACKETS.findall(text))
        cited = list(dict.fromkeys(cid for ids in found for cid in ids))
        valid = tuple(c for c in cited if c in shown)
        invalid = tuple(c for c in cited if c not in shown)
        span = trace.get_current_span()
        span.set_attribute("rag.citations", list(valid))
        span.set_attribute("rag.invalid_citations", list(invalid))
        if invalid:
            log.warning("answer cites ids that were not in the context: %s", ", ".join(invalid))
        if not cited:
            log.warning("answer has no citations")
        return Answer(question, text, valid, invalid, tuple(context))


@traced("rag.build_prompt")
def build_messages(question: str, context: list[RetrievedChunk]) -> list[dict[str, str]]:
    blocks = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in context) or "(no context)"
    user = f"Context:\n{blocks}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
