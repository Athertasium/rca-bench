"""Convert validated OTLP protobuf requests into immutable DB rows.

Pure functions, no I/O. Postgres-specific hazards handled here:
- U+0000 is not allowed in TEXT/JSONB  -> replaced with U+FFFD
- NaN/Infinity are not valid JSONB    -> stored as strings
- OTLP uint64 nanoseconds can exceed BIGINT -> BadPayloadError (dead-lettered)
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from google.protobuf.message import DecodeError as ProtoDecodeError
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from rca_collector.normalize import SpanFacts, normalize, text
from rca_collector.otlp.validate import log_problem, span_problem

JSONValue = Any
MAX_BIGINT = 2**63 - 1
UNKNOWN_SERVICE = "unknown_service"

_KINDS = {0: "unspecified", 1: "internal", 2: "server", 3: "client", 4: "producer", 5: "consumer"}
_STATUS = {0: "unset", 1: "ok", 2: "error"}


class BadPayloadError(Exception):
    """A stream entry that can never be stored; the consumer dead-letters it."""


# --- value conversion -------------------------------------------------------


def clean_text(value: str) -> str:
    return value.replace("\x00", "�")


def any_value(v: AnyValue) -> JSONValue:
    which = v.WhichOneof("value")
    if which == "string_value":
        return clean_text(v.string_value)
    if which == "bool_value":
        return v.bool_value
    if which == "int_value":
        return v.int_value
    if which == "double_value":
        d = v.double_value
        return d if math.isfinite(d) else str(d)
    if which == "bytes_value":
        return base64.b64encode(v.bytes_value).decode("ascii")
    if which == "array_value":
        return [any_value(x) for x in v.array_value.values]
    if which == "kvlist_value":
        return attributes(v.kvlist_value.values)
    return None


def attributes(kvs: Iterable[KeyValue]) -> dict[str, JSONValue]:
    """OTLP key/value list -> dict (later duplicate keys win)."""
    return {clean_text(kv.key): any_value(kv.value) for kv in kvs}


def _hex_or_none(value: bytes) -> str | None:
    return value.hex() if value else None


def _ns(value: int, what: str) -> int:
    if value > MAX_BIGINT:
        raise BadPayloadError(f"{what}={value} does not fit a Postgres BIGINT")
    return value


def _service(resource_attrs: dict[str, JSONValue]) -> str:
    name = resource_attrs.get("service.name")
    return text(name) or UNKNOWN_SERVICE  # capped: service_name is part of an index key


# --- rows -------------------------------------------------------------------


@dataclass(frozen=True)
class SpanRow:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    status_code: str
    status_message: str | None
    start_ns: int
    end_ns: int
    service_name: str
    scope_name: str | None
    scope_version: str | None
    trace_state: str | None
    attributes: dict[str, JSONValue]
    resource_attributes: dict[str, JSONValue]
    links: list[dict[str, JSONValue]]
    dropped_attributes_count: int
    dropped_events_count: int
    dropped_links_count: int
    facts: SpanFacts = field(default_factory=SpanFacts)


@dataclass(frozen=True)
class EventRow:
    trace_id: str
    span_id: str
    event_index: int
    name: str
    time_ns: int
    attributes: dict[str, JSONValue]
    dropped_attributes_count: int


@dataclass(frozen=True)
class LogRow:
    dedup_key: str
    time_ns: int | None
    observed_time_ns: int | None
    severity_number: int
    severity_text: str | None
    body: JSONValue
    trace_id: str | None
    span_id: str | None
    service_name: str
    scope_name: str | None
    attributes: dict[str, JSONValue]
    resource_attributes: dict[str, JSONValue]
    dropped_attributes_count: int
    flags: int


@dataclass(frozen=True)
class Batch:
    spans: tuple[SpanRow, ...] = ()
    events: tuple[EventRow, ...] = ()
    logs: tuple[LogRow, ...] = field(default=())

    def merge(self, other: Batch) -> Batch:
        return Batch(
            spans=self.spans + other.spans,
            events=self.events + other.events,
            logs=self.logs + other.logs,
        )

    @property
    def trace_ids(self) -> tuple[str, ...]:
        return tuple(sorted({s.trace_id for s in self.spans}))

    @property
    def is_empty(self) -> bool:
        return not (self.spans or self.events or self.logs)


# --- spans ------------------------------------------------------------------


def _span_row(
    s: Span,
    resource: dict[str, JSONValue],
    scope: tuple[str | None, str | None],
    events: list[EventRow],
) -> SpanRow:
    problem = span_problem(s)
    if problem is not None:  # the receiver validates; never trust the stream blindly
        raise BadPayloadError(problem)
    attrs = attributes(s.attributes)
    name = clean_text(s.name)
    facts = normalize(attrs, resource, [(e.name, e.attributes) for e in events], name)
    return SpanRow(
        trace_id=s.trace_id.hex(),
        span_id=s.span_id.hex(),
        parent_span_id=_hex_or_none(s.parent_span_id),
        name=name,
        kind=_KINDS.get(s.kind, "unspecified"),
        status_code=_STATUS.get(s.status.code, "unset"),
        status_message=clean_text(s.status.message) or None,
        start_ns=_ns(s.start_time_unix_nano, "start_time_unix_nano"),
        end_ns=_ns(s.end_time_unix_nano, "end_time_unix_nano"),
        service_name=_service(resource),
        scope_name=scope[0],
        scope_version=scope[1],
        trace_state=clean_text(s.trace_state) or None,
        attributes=attrs,
        resource_attributes=resource,
        links=[
            {
                "trace_id": link.trace_id.hex(),
                "span_id": link.span_id.hex(),
                "attributes": attributes(link.attributes),
            }
            for link in s.links
        ],
        dropped_attributes_count=s.dropped_attributes_count,
        dropped_events_count=s.dropped_events_count,
        dropped_links_count=s.dropped_links_count,
        facts=facts,
    )


def _event_rows(s: Span) -> list[EventRow]:
    return [
        EventRow(
            trace_id=s.trace_id.hex(),
            span_id=s.span_id.hex(),
            event_index=i,
            name=clean_text(e.name),
            time_ns=_ns(e.time_unix_nano, "event time_unix_nano"),
            attributes=attributes(e.attributes),
            dropped_attributes_count=e.dropped_attributes_count,
        )
        for i, e in enumerate(s.events)
    ]


def _resource(r: Resource) -> dict[str, JSONValue]:
    return attributes(r.attributes)


def spans_from_request(req: ExportTraceServiceRequest) -> tuple[list[SpanRow], list[EventRow]]:
    spans: list[SpanRow] = []
    events: list[EventRow] = []
    for rs in req.resource_spans:
        resource = _resource(rs.resource)
        for ss in rs.scope_spans:
            scope = (clean_text(ss.scope.name) or None, clean_text(ss.scope.version) or None)
            for s in ss.spans:
                span_events = _event_rows(s)
                spans.append(_span_row(s, resource, scope, span_events))
                events.extend(span_events)
    return spans, events


# --- logs -------------------------------------------------------------------


def _dedup_key(row: dict[str, JSONValue], source: str, ordinal: int) -> str:
    """sha256(source stream entry id, position in the request, record content).

    Redelivery of the same stream entry yields the same keys (idempotent), while
    genuinely repeated identical log lines stay separate rows.
    """
    canonical = json.dumps(
        {"source": source, "ordinal": ordinal, "record": row},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _log_row(
    r: LogRecord,
    resource: dict[str, JSONValue],
    scope_name: str | None,
    source: str,
    ordinal: int,
) -> LogRow:
    problem = log_problem(r)
    if problem is not None:
        raise BadPayloadError(problem)
    fields: dict[str, JSONValue] = {
        "time_ns": _ns(r.time_unix_nano, "time_unix_nano") or None,
        "observed_time_ns": _ns(r.observed_time_unix_nano, "observed_time_unix_nano") or None,
        "severity_number": int(r.severity_number),
        "severity_text": clean_text(r.severity_text) or None,
        "body": any_value(r.body),
        "trace_id": _hex_or_none(r.trace_id),
        "span_id": _hex_or_none(r.span_id),
        "service_name": _service(resource),
        "scope_name": scope_name,
        "attributes": attributes(r.attributes),
        "resource_attributes": resource,
    }
    return LogRow(
        dedup_key=_dedup_key(fields, source, ordinal),
        dropped_attributes_count=r.dropped_attributes_count,
        flags=r.flags,
        **fields,
    )


def logs_from_request(req: ExportLogsServiceRequest, source: str = "") -> list[LogRow]:
    rows: list[LogRow] = []
    for rl in req.resource_logs:
        resource = _resource(rl.resource)
        for sl in rl.scope_logs:
            scope_name = clean_text(sl.scope.name) or None
            for r in sl.log_records:
                rows.append(_log_row(r, resource, scope_name, source, len(rows)))
    return rows


# --- stream entries ---------------------------------------------------------


def rows_from_entry(kind: bytes, payload: bytes, source: str = "") -> Batch:
    """Decode one Redis stream entry (see rca_collector.queue for the contract).

    `source` is the stream entry id; it scopes log dedup keys to that entry.
    """
    try:
        if kind == b"traces":
            spans, events = spans_from_request(ExportTraceServiceRequest.FromString(payload))
            return Batch(spans=tuple(spans), events=tuple(events))
        if kind == b"logs":
            return Batch(
                logs=tuple(logs_from_request(ExportLogsServiceRequest.FromString(payload), source))
            )
    except ProtoDecodeError as err:
        raise BadPayloadError(f"invalid protobuf payload: {err}") from err
    raise BadPayloadError(f"unknown entry kind {kind!r}")
