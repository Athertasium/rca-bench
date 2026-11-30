"""Per-item validation. Invalid spans/log records are dropped and reported via
OTLP partial success; valid ones in the same request are still accepted."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span

TRACE_ID_LEN = 16
SPAN_ID_LEN = 8
MAX_SEVERITY = 24
_MAX_REASONS = 3


@dataclass(frozen=True)
class FilterResult[R]:
    request: R
    accepted: int
    rejected: int
    error_message: str


def _valid_id(value: bytes, length: int) -> bool:
    return len(value) == length and any(value)


def span_problem(s: Span) -> str | None:
    if not _valid_id(s.trace_id, TRACE_ID_LEN):
        return "trace_id must be 16 non-zero bytes"
    if not _valid_id(s.span_id, SPAN_ID_LEN):
        return "span_id must be 8 non-zero bytes"
    if s.parent_span_id and not _valid_id(s.parent_span_id, SPAN_ID_LEN):
        return "parent_span_id must be empty or 8 non-zero bytes"
    if s.end_time_unix_nano < s.start_time_unix_nano:
        return "end_time_unix_nano is before start_time_unix_nano"
    return None


def log_problem(r: LogRecord) -> str | None:
    if r.trace_id and not _valid_id(r.trace_id, TRACE_ID_LEN):
        return "trace_id must be empty or 16 non-zero bytes"
    if r.span_id and not _valid_id(r.span_id, SPAN_ID_LEN):
        return "span_id must be empty or 8 non-zero bytes"
    if r.span_id and not r.trace_id:
        return "span_id set without trace_id"
    if not 0 <= r.severity_number <= MAX_SEVERITY:
        return "severity_number must be within 0..24"
    return None


def _message(kind: str, reasons: Counter[str]) -> str:
    if not reasons:
        return ""
    total = sum(reasons.values())
    top = "; ".join(f"{r} ({n})" for r, n in reasons.most_common(_MAX_REASONS))
    return f"rejected {total} {kind}: {top}"


def filter_traces(req: ExportTraceServiceRequest) -> FilterResult[ExportTraceServiceRequest]:
    reasons: Counter[str] = Counter()
    out = ExportTraceServiceRequest()
    accepted = 0
    for rs in req.resource_spans:
        new_rs = ResourceSpans(resource=rs.resource, schema_url=rs.schema_url)
        for ss in rs.scope_spans:
            kept = []
            for s in ss.spans:
                problem = span_problem(s)
                if problem is None:
                    kept.append(s)
                else:
                    reasons[problem] += 1
            if kept:
                new_rs.scope_spans.append(
                    ScopeSpans(scope=ss.scope, schema_url=ss.schema_url, spans=kept)
                )
                accepted += len(kept)
        if new_rs.scope_spans:
            out.resource_spans.append(new_rs)
    request = req if not reasons else out
    return FilterResult(request, accepted, sum(reasons.values()), _message("spans", reasons))


def filter_logs(req: ExportLogsServiceRequest) -> FilterResult[ExportLogsServiceRequest]:
    reasons: Counter[str] = Counter()
    out = ExportLogsServiceRequest()
    accepted = 0
    for rl in req.resource_logs:
        new_rl = ResourceLogs(resource=rl.resource, schema_url=rl.schema_url)
        for sl in rl.scope_logs:
            kept = []
            for r in sl.log_records:
                problem = log_problem(r)
                if problem is None:
                    kept.append(r)
                else:
                    reasons[problem] += 1
            if kept:
                new_rl.scope_logs.append(
                    ScopeLogs(scope=sl.scope, schema_url=sl.schema_url, log_records=kept)
                )
                accepted += len(kept)
        if new_rl.scope_logs:
            out.resource_logs.append(new_rl)
    request = req if not reasons else out
    return FilterResult(request, accepted, sum(reasons.values()), _message("log records", reasons))
