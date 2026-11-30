"""The policy knowledge base: ``## `` sections of ``kb/*.md``, keyword search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {"a", "an", "and", "are", "be", "can", "do", "does", "for", "from", "how", "i", "in"}
    | {"is", "it", "my", "of", "on", "or", "the", "to", "what", "when", "where", "which"}
    | {"who", "why", "will", "with", "you", "your"}
)


@dataclass(frozen=True)
class Section:
    section_id: str  # <file stem>#<ordinal>
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    section: Section
    score: int  # distinct query words found in the section


def terms(text: str) -> frozenset[str]:
    return frozenset(w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS)


def load_sections(directory: Path) -> list[Section]:
    """Every ``## heading`` + body of every ``*.md`` file (text before the first is ignored)."""
    if not directory.is_dir():
        raise FileNotFoundError(f"knowledge base directory not found: {directory}")
    sections: list[Section] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        parts = re.split(r"^## +", text, flags=re.MULTILINE)[1:]
        for ordinal, part in enumerate(parts):
            title, _, body = part.partition("\n")
            sections.append(Section(f"{path.stem}#{ordinal}", title.strip(), body.strip()))
    return sections


def search(sections: list[Section], query: str, top_k: int) -> list[Hit]:
    """Sections sharing the most words with ``query`` (ties by id); no match -> []."""
    wanted = terms(query)
    hits = [Hit(s, len(wanted & terms(f"{s.title} {s.text}"))) for s in sections]
    matched = [h for h in hits if h.score > 0]
    matched.sort(key=lambda h: (-h.score, h.section.section_id))
    return matched[:top_k]
