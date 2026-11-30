"""Response models of the query API.

Times are returned twice: exact integer nanoseconds (``*_ns``, the values the
agent should compare) and an RFC 3339 string with all 9 fractional digits for
humans. The string is built from integers, so no float rounding.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_NS_PER_S = 1_000_000_000


def ns_to_iso(ns: int | None) -> str | None:
    if ns is None:
        return None
    seconds, frac = divmod(ns, _NS_PER_S)
    stamp = _EPOCH + timedelta(seconds=seconds)
    return f"{stamp:%Y-%m-%dT%H:%M:%S}.{frac:09d}Z"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class SpanEvent(_Frozen):
    event_index: int
    name: str
    time_ns: int
    time: str | None
    attributes: dict[str, Any]
    dropped_attributes_count: int


class SpanSummary(_Frozen):
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    status_code: str
    status_message: str | None
    service_name: str
    start_ns: int
    end_ns: int
    duration_ns: int
    start_time: str | None
    # typed facts extracted at ingest (rca_collector.normalize); nulls omitted
    facts: dict[str, Any]


class TreeSpan(SpanSummary):
    depth: int
    child_count: int
    is_orphan: bool  # parent never ingested (or self/cyclic parent)
    parent_omitted: bool  # parent exists but was cut by the span limit
    attributes: dict[str, Any]
    events: list[SpanEvent]


class SpanDetail(SpanSummary):
    scope_name: str | None
    scope_version: str | None
    trace_state: str | None
    attributes: dict[str, Any]
    resource_attributes: dict[str, Any]
    links: list[Any]
    events: list[SpanEvent]
    dropped_attributes_count: int
    dropped_events_count: int
    dropped_links_count: int


class TraceSummary(_Frozen):
    trace_id: str
    service_name: str | None
    root_span_id: str | None  # null until the root span has been ingested
    root_span_name: str | None
    start_ns: int | None
    end_ns: int | None
    duration_ns: int | None
    start_time: str | None
    span_count: int
    error_count: int


class TraceTree(_Frozen):
    trace: TraceSummary
    spans: list[TreeSpan]  # depth-first pre-order; children sorted by start time
    truncated: bool  # over max_trace_spans: error paths kept first, then earliest
    omitted_spans: int


class LogEntry(_Frozen):
    id: int
    time_ns: int | None
    observed_time_ns: int | None
    time: str | None
    severity_number: int | None
    severity_text: str | None
    body: Any
    trace_id: str | None
    span_id: str | None
    service_name: str
    scope_name: str | None
    attributes: dict[str, Any]


class Page[T](_Frozen):
    items: list[T]
    next_cursor: str | None  # pass back as ?cursor= for the next page; null = last page
