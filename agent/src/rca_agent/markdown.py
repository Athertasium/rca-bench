"""Untrusted text (LLM output, span names from a trace) made safe to put in an issue.

Report text can repeat anything an app logged, so it must not ping people, reference
other issues, load images, inject HTML, drive a terminal or carry a credential.
Inline `code` survives (nothing inside it is active); everything else is escaped.
"""

from __future__ import annotations

import re
import unicodedata

ZWSP = chr(0x200B)  # breaks @mentions, #references and bare URLs; invisible
_REDACTED = "[redacted]"
_SECRETS = (
    re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[abeoprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]+"),  # JWT
    re.compile(r"(?i)\b(?<=bearer )[\w.~+/=-]{8,}|(?<=authorization: basic )[\w+/]{8,}={0,2}"),
    re.compile(r"(?<=://)[^\s/@:]*:[^\s/@]+(?=@)"),  # user:password in a URL
    # NAME=value, NAME: value, "name": "value"; a plain number is config, not a secret
    re.compile(
        r"(?i)(?<![a-z0-9])(?:api[_-]?key|access[_-]?key|password|passwd|secret|token)"
        r"[\"']?\s{0,3}[=:]\s{0,3}[\"']?(?!\d+(?:\W|$))[^\s&,;`'\"<>(){}\[\]]{4,}"
    ),
)
_CODE = re.compile(r"(`[^`\n]+`)")
_SPECIAL = re.compile(r"([\\`*_\[\]<>|~!&$])")
_REFERENCE = re.compile(r"(@|#(?=\d)|(?<=\b[Gg][Hh])-(?=\d))")
_URL = re.compile(r"(?i)\b(https?|ftp)(:(?=//))|\b(mailto|xmpp)(:)|\b(www)(\.)")
_RULE = re.compile(r"^(?=[-=+]+\s*$|[-+]{2,}|#{1,6}(?:\s|$))")  # heading / horizontal rule
# commit-like hex (GitHub autolinks it): at least one digit and one letter
_SHA = re.compile(r"\b(?=[a-f]*\d)(?=\d*[a-f])[0-9a-f]{7,40}\b")


def plain(text: str) -> str:
    """No control / format characters (escape sequences, bidi overrides), no secrets."""
    kept = "".join(
        c
        for c in text.replace("\r\n", "\n").replace("\t", " ")
        if c == "\n" or unicodedata.category(c) not in ("Cc", "Cf", "Cs", "Zl", "Zp")
    )
    for pattern in _SECRETS:
        kept = pattern.sub(_REDACTED, kept)
    return kept


def one_line(text: str) -> str:
    return " ".join(plain(text).split())


def unlinked(text: str) -> str:
    """No live mentions, references or URLs (for text that is not markdown: titles)."""
    text = _REFERENCE.sub(lambda m: m[0] + ZWSP, text)
    return _URL.sub(lambda m: ZWSP.join(g for g in m.groups() if g), text)


def _inert(text: str) -> str:
    return _SHA.sub(r"`\g<0>`", unlinked(_SPECIAL.sub(r"\\\1", text)))


def _escape(line: str) -> str:
    return "".join(p if _CODE.fullmatch(p) else _inert(p) for p in _CODE.split(line))


def inline(text: str) -> str:
    """One line of escaped markdown."""
    return _RULE.sub(r"\\", _escape(one_line(text)))


def block(text: str) -> str:
    """Escaped markdown keeping the line breaks (so plain lists still read as lists)."""
    lines = (" ".join(line.split()) for line in plain(text).split("\n"))
    return "\n".join(_RULE.sub(r"\\", _escape(line)) for line in lines).strip()


def code(text: str, limit: int = 200) -> str:
    """An inline code span (inert: no mentions, links or HTML)."""
    value = one_line(text).replace("`", "'")
    return f"`{value[:limit] + '…' if len(value) > limit else value or ' '}`"
