"""Opaque keyset-pagination cursors: base64url(JSON list of the last row's sort key)."""

from __future__ import annotations

import base64
import binascii
import json

_MAX_LEN = 512

Part = int | str


class InvalidCursorError(ValueError):
    pass


def encode_cursor(*parts: Part) -> str:
    raw = json.dumps(list(parts), separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str, types: tuple[type[int] | type[str], ...]) -> tuple[Part, ...]:
    """Decode and type-check a cursor; raise InvalidCursorError on anything unexpected."""
    if len(cursor) > _MAX_LEN:
        raise InvalidCursorError("cursor too long")
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        parts = json.loads(raw)
    except (binascii.Error, ValueError) as err:
        raise InvalidCursorError("malformed cursor") from err
    if not isinstance(parts, list) or len(parts) != len(types):
        raise InvalidCursorError("malformed cursor")
    for part, typ in zip(parts, types, strict=True):
        # bool is an int subclass; reject it explicitly
        if type(part) is not typ:
            raise InvalidCursorError("malformed cursor")
    return tuple(parts)
