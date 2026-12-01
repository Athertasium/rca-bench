"""Trace tools over the collector's query API: get_trace, get_span, search_spans, get_logs,
deploy_meta.

Outputs are compact: times in ms relative to the trace start, typed `facts` from the
collector, and only short attributes inline. Long ones (prompts, completions, stack
traces) are listed under `omitted_attributes`, so the model can fetch them with get_span.
List outputs keep within a size budget: get_trace keeps error spans and their ancestors
first, then the rest in tree order, and says how many spans it left out.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from rca_agent.tools.base import ToolError, ToolInput, clip, clip_middle, compact_value

SpanIdArg = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{16}$")]
TraceIdArg = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{32}$")]
AttrFilter = Annotated[str, StringConstraints(pattern=r"^[^=\s][^=]*=.*$", max_length=300)]
INLINE_ATTR_LIMIT = 160  # attributes with a longer JSON value are omitted from get_trace
LIST_BUDGET_CHARS = 11_000  # list outputs stay below this (the hard cap is 16k)
MAX_EXCEPTIONS_PER_SPAN = 3  # in get_trace; get_span shows them all
STACKTRACE_CHARS = 3000
SPAN_ATTRS_BUDGET = 7_000  # get_span: attributes after events, within this budget
# deployment facts and the resource attributes they may come from (current names first)
_DEPLOY_KEYS: dict[str, tuple[str, ...]] = {
    "service.name": ("service.name",),
    "service.version": ("service.version",),
    "deployment.id": ("deployment.id",),
    "deployment.environment": ("deployment.environment.name", "deployment.environment"),
    "vcs.revision": ("vcs.ref.head.revision", "git.commit.sha"),
}


class QueryClient:
    """GET JSON from the query API; failures become ToolError messages for the model."""

    def __init__(self, base_url: str, timeout_s: float = 10.0) -> None:
        if urllib.parse.urlsplit(base_url).scheme not in ("http", "https"):
            raise ValueError(f"query API URL must be http(s): {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        # a local API: never route it through a system proxy
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        query = {k: v for k, v in (params or {}).items() if v is not None and v != []}
        url = f"{self.base_url}{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query, doseq=True)
        try:
            with self._opener.open(url, timeout=self.timeout_s) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            detail = err.read(500).decode("utf-8", "replace")
            if err.code == 404:
                raise ToolError(f"not found: {path}") from err
            raise ToolError(f"query API answered {err.code} for {path}: {detail}") from err
        except (OSError, urllib.error.URLError, ValueError) as err:
            raise ToolError(f"query API unavailable: {err}") from err


# --- compaction ----------------------------------------------------------------------------


def _ms(ns: int | None) -> float | None:
    return None if ns is None else round(ns / 1e6, 3)


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":")))


def _short_attributes(attrs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    kept, omitted = {}, []
    for key, value in sorted(attrs.items()):
        if _size(value) <= INLINE_ATTR_LIMIT:
            kept[key] = value
        else:
            omitted.append(key)
    return kept, omitted


def _exceptions(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The last few exception events (the escaped one is usually last)."""
    out = []
    for event in events:
        if event.get("name") == "exception":
            attrs = event.get("attributes", {})
            out.append(
                {
                    "type": attrs.get("exception.type"),
                    "message": clip(str(attrs.get("exception.message", "")), 300),
                    "escaped": attrs.get("exception.escaped"),
                }
            )
    return out[-MAX_EXCEPTIONS_PER_SPAN:]


def compact_span(span: dict[str, Any], trace_start_ns: int | None) -> dict[str, Any]:
    attrs, omitted = _short_attributes(span.get("attributes") or {})
    start = span.get("start_ns")
    out: dict[str, Any] = {
        "span_id": span["span_id"],
        "parent_span_id": span.get("parent_span_id"),
        "depth": span.get("depth"),
        "name": span["name"],
        "service": span.get("service_name"),
        "kind": span.get("kind"),
        "status": span.get("status_code"),
        "start_ms": _ms(start - trace_start_ns) if start is not None and trace_start_ns else None,
        "duration_ms": _ms(span.get("duration_ns")),
        "facts": span.get("facts") or {},
        "attributes": attrs or None,
    }
    if span.get("status_message"):
        out["status_message"] = clip(span["status_message"], 300)
    exceptions = _exceptions(span.get("events") or [])
    if exceptions:
        out["exceptions"] = exceptions
    if omitted:
        out["omitted_attributes"] = omitted
    if span.get("is_orphan"):
        out["is_orphan"] = True
    return {k: v for k, v in out.items() if v is not None}


def _error_paths(spans: list[dict[str, Any]]) -> set[str]:
    """Ids of error spans and all their ancestors."""
    parents = {s["span_id"]: s.get("parent_span_id") for s in spans}
    keep: set[str] = set()
    for span in spans:
        if span.get("status_code") == "error":
            sid: str | None = span["span_id"]
            while sid and sid not in keep:
                keep.add(sid)
                sid = parents.get(sid)
    return keep


def _within_budget(
    items: Iterable[dict[str, Any]], budget: int, limit: int
) -> list[dict[str, Any]]:
    """Items in order while they fit; an oversized item is skipped, not a stop sign."""
    kept: list[dict[str, Any]] = []
    used = 0
    for item in items:
        if len(kept) >= limit:
            break
        size = _size(item)
        if used + size > budget:
            continue
        kept.append(item)
        used += size
    return kept


def _event(event: dict[str, Any]) -> dict[str, Any]:
    attrs = dict(event.get("attributes") or {})
    stack = attrs.pop("exception.stacktrace", None)
    out = {"name": event.get("name"), "time": event.get("time"),
           "attributes": compact_value(attrs, 1000)}  # fmt: skip
    if stack is not None:
        out["attributes"]["exception.stacktrace"] = clip_middle(str(stack), STACKTRACE_CHARS)
    return out


def _attributes_within(attrs: dict[str, Any], budget: int) -> tuple[dict[str, Any], list[str]]:
    """Attributes (long values clipped to 2000 chars), shortest first, within `budget`."""
    compact = {k: compact_value(v, 2000) for k, v in attrs.items()}
    kept: dict[str, Any] = {}
    omitted: list[str] = []
    used = 0
    for key in sorted(compact, key=lambda k: (_size(compact[k]), k)):
        size = _size(compact[key]) + len(key)
        if used + size > budget:
            omitted.append(key)
            continue
        kept[key] = compact[key]
        used += size
    return dict(sorted(kept.items())), sorted(omitted)


# --- inputs ---------------------------------------------------------------------------------


class GetTraceArgs(ToolInput):
    trace_id: TraceIdArg | None = Field(
        default=None, description="default: the trace under investigation"
    )
    max_spans: int = Field(default=60, ge=1, le=300)


class GetSpanArgs(ToolInput):
    span_id: SpanIdArg
    trace_id: TraceIdArg | None = Field(default=None, description="default: investigated trace")


class SearchSpansArgs(ToolInput):
    trace_id: TraceIdArg | None = None
    service: str | None = Field(default=None, max_length=256)
    name: str | None = Field(default=None, max_length=256, description="exact span name")
    name_contains: str | None = Field(default=None, max_length=256)
    status: Literal["error", "ok", "unset"] | None = None
    exception_type: str | None = Field(default=None, max_length=256)
    error_type: str | None = Field(default=None, max_length=256)
    min_http_status: int | None = Field(default=None, ge=100, le=599)
    model: str | None = Field(default=None, max_length=256)
    tool: str | None = Field(default=None, max_length=256)
    deployment_id: str | None = Field(default=None, max_length=256)
    service_version: str | None = Field(default=None, max_length=256)
    min_duration_ms: float | None = Field(default=None, ge=0)
    attributes: list[AttrFilter] = Field(
        default_factory=list, max_length=5, description='exact matches like "rag.retrieved_count=0"'
    )
    limit: int = Field(default=15, ge=1, le=50)


class GetLogsArgs(ToolInput):
    trace_id: TraceIdArg | None = Field(default=None, description="default: investigated trace")
    span_id: SpanIdArg | None = None
    min_severity: int | None = Field(
        default=None, ge=0, le=24, description="9 = INFO, 13 = WARN, 17 = ERROR"
    )
    limit: int = Field(default=50, ge=1, le=100)


class DeployMetaArgs(ToolInput):
    trace_id: TraceIdArg | None = Field(default=None, description="default: investigated trace")
    history: int = Field(default=5, ge=1, le=10, description="earlier traces to compare")


# --- handlers -----------------------------------------------------------------------------


class TraceTools:
    def __init__(self, client: QueryClient, trace_id: str) -> None:
        self.client = client
        self.trace_id = trace_id.lower()

    def _tid(self, trace_id: str | None) -> str:
        return (trace_id or self.trace_id).lower()

    def get_trace(self, args: GetTraceArgs) -> dict[str, Any]:
        tid = self._tid(args.trace_id)
        tree = self.client.get(f"/api/v1/traces/{tid}")
        trace, spans = tree["trace"], tree["spans"]
        compact = {s["span_id"]: compact_span(s, trace.get("start_ns")) for s in spans}
        priority = _error_paths(spans)
        ordered = [s["span_id"] for s in spans if s["span_id"] in priority]
        ordered += [s["span_id"] for s in spans if s["span_id"] not in priority]
        chosen = {s["span_id"] for s in _within_budget(
            (compact[sid] for sid in ordered), LIST_BUDGET_CHARS, args.max_spans)}  # fmt: skip
        shown = [compact[s["span_id"]] for s in spans if s["span_id"] in chosen]  # tree order
        omitted = len(spans) - len(shown) + int(tree.get("omitted_spans") or 0)
        out = {
            "trace_id": tid,
            "root_span": trace.get("root_span_name"),
            "service": trace.get("service_name"),
            "start_time": trace.get("start_time"),
            "duration_ms": _ms(trace.get("duration_ns")),
            "span_count": trace.get("span_count"),
            "error_count": trace.get("error_count"),
            "spans": shown,
            "omitted_spans": omitted,
        }
        if omitted:
            out["note"] = "error spans and their ancestors were kept first; use search_spans " \
                "with trace_id, or get_span, for the rest"  # fmt: skip
        return out

    def get_span(self, args: GetSpanArgs) -> dict[str, Any]:
        tid = self._tid(args.trace_id)
        span = self.client.get(f"/api/v1/traces/{tid}/spans/{args.span_id.lower()}")
        events = [_event(e) for e in (span.get("events") or [])[-20:]]
        attributes, omitted = _attributes_within(span.get("attributes") or {}, SPAN_ATTRS_BUDGET)
        out = {
            "span_id": span["span_id"],
            "parent_span_id": span.get("parent_span_id"),
            "name": span["name"],
            "kind": span.get("kind"),
            "status": span.get("status_code"),
            "status_message": span.get("status_message"),
            "service": span.get("service_name"),
            "start_time": span.get("start_time"),
            "duration_ms": _ms(span.get("duration_ns")),
            "scope": span.get("scope_name"),
            "facts": span.get("facts") or {},
            "events": events,  # before attributes: exceptions survive any truncation
            "attributes": attributes,
            "resource": compact_value(span.get("resource_attributes") or {}, 300),
            "links": len(span.get("links") or []),
        }
        if omitted:
            out["omitted_attributes"] = omitted
        return out

    def search_spans(self, args: SearchSpansArgs) -> dict[str, Any]:
        params: dict[str, Any] = args.model_dump(
            exclude={"min_duration_ms", "attributes", "trace_id"}, exclude_none=True
        )
        params["trace_id"] = args.trace_id.lower() if args.trace_id else None
        params["attr"] = list(args.attributes)
        if args.min_duration_ms is not None:
            params["min_duration_ns"] = int(args.min_duration_ms * 1e6)
        page = self.client.get("/api/v1/spans", params)
        rows = []
        for span in page["items"]:
            row = compact_span({**span, "attributes": {}}, None)
            rows.append({"trace_id": span["trace_id"], "start_time": span.get("start_time"), **row})
        shown = _within_budget(rows, LIST_BUDGET_CHARS, len(rows))
        more = page.get("next_cursor") is not None or len(shown) < len(rows)
        return {"spans": shown, "more": more}

    def get_logs(self, args: GetLogsArgs) -> dict[str, Any]:
        tid = self._tid(args.trace_id)
        params = {
            "span_id": args.span_id.lower() if args.span_id else None,
            "min_severity": args.min_severity,
            "limit": args.limit,
        }
        page = self.client.get(f"/api/v1/traces/{tid}/logs", params)
        logs = []
        for entry in page["items"]:
            attrs, _ = _short_attributes(entry.get("attributes") or {})
            logs.append(
                {
                    "time": entry.get("time"),
                    "severity": entry.get("severity_text") or entry.get("severity_number"),
                    "body": compact_value(entry.get("body"), 500),
                    "span_id": entry.get("span_id"),
                    "service": entry.get("service_name"),
                    "attributes": attrs,
                }
            )
        shown = _within_budget(logs, LIST_BUDGET_CHARS, len(logs))
        more = page.get("next_cursor") is not None or len(shown) < len(logs)
        return {"trace_id": tid, "logs": shown, "more": more}

    def _deployment(self, trace_id: str, root_span_id: str | None) -> dict[str, Any]:
        if not root_span_id:
            return {}
        span = self.client.get(f"/api/v1/traces/{trace_id}/spans/{root_span_id}")
        resource = span.get("resource_attributes") or {}
        out = {}
        for key, sources in _DEPLOY_KEYS.items():
            value = next((resource[s] for s in sources if resource.get(s)), None)
            if value is not None:
                out[key] = value
        return out

    def deploy_meta(self, args: DeployMetaArgs) -> dict[str, Any]:
        tid = self._tid(args.trace_id)
        trace = self.client.get(f"/api/v1/traces/{tid}")["trace"]
        current = self._deployment(tid, trace.get("root_span_id"))
        service = trace.get("service_name")
        earlier: list[dict[str, Any]] = []
        if service and trace.get("start_ns"):
            params = {"service": service, "until_ns": trace["start_ns"] - 1, "limit": args.history}
            for item in self.client.get("/api/v1/traces", params)["items"]:
                entry = {"trace_id": item["trace_id"], "start_time": item.get("start_time"),
                         "errors": item.get("error_count")}  # fmt: skip
                try:
                    entry |= self._deployment(item["trace_id"], item.get("root_span_id"))
                except ToolError as err:  # one unreadable trace must not hide the others
                    entry["error"] = str(err)
                earlier.append(entry)
        previous = earlier[0] if earlier else None
        changed = []
        if previous and current:
            changed = sorted(k for k in _DEPLOY_KEYS if previous.get(k) != current.get(k))
        out: dict[str, Any] = {
            "trace_id": tid,
            "current": current,
            "previous_trace": previous,
            "changed_since_previous": changed,
            "earlier_traces": earlier,
        }
        if not current:
            out["note"] = "the trace has no root span yet, so its deployment is unknown"
        return out
