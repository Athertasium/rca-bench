"""OTLP/HTTP wire handling: content types, compression, protobuf and OTLP/JSON.

OTLP/JSON differs from canonical proto3 JSON in one way that matters: trace and
span IDs are hex strings, not base64. We translate those fields in both directions.
Unknown JSON fields are ignored, as the OTLP spec requires of receivers.
"""

from __future__ import annotations

import base64
import binascii
import json
import zlib
from collections.abc import Callable
from typing import Any

from google.protobuf import json_format
from google.protobuf.message import DecodeError as ProtoDecodeError
from google.protobuf.message import Message

PROTOBUF = "application/x-protobuf"
JSON = "application/json"
_SUPPORTED = (PROTOBUF, JSON)
_ID_FIELDS = frozenset(
    {"traceId", "spanId", "parentSpanId", "trace_id", "span_id", "parent_span_id"}
)


class OtlpError(Exception):
    """Base class: the request cannot be accepted as sent."""


class DecodeError(OtlpError):
    """Malformed payload (HTTP 400, not retryable)."""


class PayloadTooLargeError(OtlpError):
    """Body or decompressed body over the configured limit (HTTP 413)."""


class UnsupportedMediaTypeError(OtlpError):
    """Content-Type other than protobuf/JSON (HTTP 415)."""


class UnsupportedEncodingError(OtlpError):
    """Content-Encoding other than gzip/identity (HTTP 415)."""


def media_type(content_type: str | None) -> str:
    base = (content_type or "").split(";", 1)[0].strip().lower()
    if base not in _SUPPORTED:
        raise UnsupportedMediaTypeError(f"unsupported Content-Type {_short(content_type)!r}")
    return base


def decompress(body: bytes, encoding: str | None, *, max_bytes: int) -> bytes:
    enc = (encoding or "identity").strip().lower()
    if enc == "identity":
        data = body
    elif enc == "gzip":
        inflater = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
        try:
            data = inflater.decompress(body, max_bytes + 1)
        except zlib.error as err:
            raise DecodeError(f"invalid gzip body: {_short(err)}") from err
        if not inflater.eof and len(data) <= max_bytes:
            raise DecodeError("truncated gzip body")
    else:
        raise UnsupportedEncodingError(f"unsupported Content-Encoding {_short(encoding)!r}")
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"decompressed body exceeds {max_bytes} bytes")
    return data


# Where OTLP/JSON carries hex ids: request -> resource -> scope -> item (+ item links).
# Converting only these paths keeps attribute values and unknown fields untouched.
_PATHS = (
    (("resourceSpans", "resource_spans"), ("scopeSpans", "scope_spans"), ("spans",)),
    (("resourceLogs", "resource_logs"), ("scopeLogs", "scope_logs"), ("logRecords", "log_records")),
)
_LINK_KEYS = ("links",)


def _dicts(node: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if not isinstance(node, dict):
        return []
    found: list[dict[str, Any]] = []
    for key in keys:
        value = node.get(key)
        if isinstance(value, list):
            found.extend(v for v in value if isinstance(v, dict))
    return found


def _convert_item(item: dict[str, Any], convert: Callable[[str], str]) -> None:
    for key in _ID_FIELDS:
        if isinstance(item.get(key), str):
            item[key] = convert(item[key])


def _convert_ids(obj: dict[str, Any], convert: Callable[[str], str]) -> dict[str, Any]:
    """Convert ids at known OTLP paths IN PLACE and return `obj`.

    Only called on dicts this module just created (json.loads / MessageToDict) and
    never shares; copying would double peak memory for large exports.
    """
    out = obj
    for resource_keys, scope_keys, item_keys in _PATHS:
        for resource in _dicts(out, resource_keys):
            for scope in _dicts(resource, scope_keys):
                for item in _dicts(scope, item_keys):
                    _convert_item(item, convert)
                    for link in _dicts(item, _LINK_KEYS):
                        _convert_item(link, convert)
    return out


def _hex_to_b64(value: str) -> str:
    try:
        return base64.b64encode(bytes.fromhex(value)).decode("ascii")
    except ValueError as err:
        raise DecodeError(f"id {_short(value)!r} is not hex") from err


def _b64_to_hex(value: str) -> str:
    try:
        return base64.b64decode(value, validate=True).hex()
    except (binascii.Error, ValueError):  # pragma: no cover - produced by protobuf itself
        return value


def decode[M: Message](body: bytes, mtype: str, message_cls: type[M]) -> M:
    if mtype == PROTOBUF:
        try:
            return message_cls.FromString(body)
        except (ProtoDecodeError, RecursionError) as err:
            raise DecodeError(f"invalid protobuf: {_short(err)}") from err
    try:
        obj = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as err:
        raise DecodeError(f"invalid JSON: {_short(err)}") from err
    if not isinstance(obj, dict):
        raise DecodeError("OTLP/JSON body must be an object")
    try:
        return json_format.ParseDict(
            _convert_ids(obj, _hex_to_b64), message_cls(), ignore_unknown_fields=True
        )
    except DecodeError:
        raise
    # ParseDict can also raise TypeError/ValueError/AttributeError/RecursionError on odd
    # shapes; any failure to decode is the client's (non-retryable) 400, never a 500.
    except Exception as err:
        raise DecodeError(f"invalid OTLP/JSON: {_short(err)}") from err


def encode(message: Message, mtype: str) -> bytes:
    if mtype == PROTOBUF:
        return message.SerializeToString()
    obj = json_format.MessageToDict(message)
    return json.dumps(_convert_ids(obj, _b64_to_hex), separators=(",", ":")).encode("utf-8")


def _short(value: object, limit: int = 120) -> str:
    """Bound client-controlled text before it reaches logs or error bodies."""
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."
