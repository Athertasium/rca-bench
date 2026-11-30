"""Split markdown documents into chunks with stable ids (``<doc>#<n>``)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from rca_rag_qa.telemetry import traced

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_HEADING_LINE = re.compile(r"^#{1,6}(\s|$)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    ordinal: int
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def load_documents(corpus_dir: Path) -> list[Document]:
    """Every ``*.md`` file in the directory; the id is the file stem."""
    files = sorted(corpus_dir.glob("*.md"))
    return [Document(f.stem, f.read_text(encoding="utf-8")) for f in files]


def _paragraphs(text: str) -> list[str]:
    """Blank-line separated blocks, whitespace collapsed. Markdown heading *lines* are
    titles, not content: they are dropped, the rest of their block is kept."""
    out = []
    for block in _PARAGRAPH_BREAK.split(text):
        lines = [ln for ln in block.splitlines() if not _HEADING_LINE.match(ln.strip())]
        body = " ".join(" ".join(lines).split())
        if body:
            out.append(body)
    return out


def _pieces(paragraph: str, size: int) -> list[str]:
    """A paragraph that fits, else its sentences (hard-cut if a sentence is too long)."""
    if len(paragraph) <= size:
        return [paragraph]
    out: list[str] = []
    for sentence in _SENTENCE_END.split(paragraph):
        out.extend(sentence[i : i + size] for i in range(0, len(sentence), size))
    return out


@traced("rag.chunk")
def chunk_document(doc: Document, size: int) -> list[Chunk]:
    """Greedily pack paragraphs (or sentences) into chunks of at most ``size`` chars."""
    texts: list[str] = []
    current = ""
    for paragraph in _paragraphs(doc.text):
        for piece in _pieces(paragraph, size):
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) <= size:
                current = candidate
            else:
                texts.append(current)
                current = piece
    if current:
        texts.append(current)
    return [Chunk(f"{doc.doc_id}#{i}", doc.doc_id, i, t) for i, t in enumerate(texts)]
