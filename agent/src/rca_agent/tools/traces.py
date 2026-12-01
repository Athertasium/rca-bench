"""Trace tools over the collector's query API: get_trace, get_span, search_spans, get_logs,
deploy_meta.

Outputs are compact: times in ms relative to the trace start, typed `facts` from the
collector, and only short attributes inline. Long ones (prompts, completions, stack
traces) are listed under `omitted_attributes`, so the model can fetch them with get_span.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from rca_agent.tools.base import ToolError, ToolInput, clip, compact_value

SpanIdArg = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{16}$")]
TraceIdArg = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{32}$")]
InlineAttrLimit = 160  # attributes with a longer JSON value are omitted from get_trace
_DEPLOY_KEYS = (
    "service.name",
    "service.version",
    "deployment.id",
    "deployment.environment.name",
    "vcs.ref.head.revision",
)


class QueryClient:
    """GET JSON from the query API; failures become ToolError messages for the model."""

    def __init__(self, base_url: str, timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        query = {k: v for k, v in (params or {}).items() if v is not None and v != []}
        url = f"{self.base_url}{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query, doseq=True)
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:  # noqa: S310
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


def _short_attributes(attrs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    kept, omitted = {}, []
    for key, value in sorted(attrs.items()):
        if len(json.dumps(value, ensure_ascii=False, default=str)) <= InlineAttrLimit:
            kept[key] = value
        else:
            omitted.append(key)
    return kept, omitted


def _exceptions(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
    return out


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
        "attributes": attrs,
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


# --- inputs ---------------------------------------------------------------------------------


class GetTraceArgs(ToolInput):
    trace_id: TraceIdArg | None = Field(
        default=None, description="default: the trace under investigation"
    )
    max_spans: int = Field(default=150, ge=1, le=500)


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
    attributes: list[str] = Field(
        default_factory=list, max_length=5, description='exact matches like "rag.retrieved_count=0"'
    )
    limit: int = Field(default=20, ge=1, le=50)


class GetLogsArgs(ToolInput):
    trace_id: TraceIdArg | None = Field(default=None, description="default: investigated trace")
    span_id: SpanIdArg | None = None
    min_severity: int | None = Field(
        default=None, ge=0, le=24, description="9 = INFO, 13 = WARN, 17 = ERROR"
    )
    limit: int = Field(default=50, ge=1, le=100)


class DeployMetaArgs(ToolInput):
    trace_id: TraceIdArg | None = Field(default=None, description="default: investigated trace")
    history: int = Field(default=10, ge=1, le=20, description="earlier traces to compare")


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
        trace = tree["trace"]
        spans = tree["spans"]
        shown = spans[: args.max_spans]
        return {
            "trace_id": tid,
            "root_span": trace.get("root_span_name"),
            "service": trace.get("service_name"),
            "start_time": trace.get("start_time"),
            "duration_ms": _ms(trace.get("duration_ns")),
            "span_count": trace.get("span_count"),
            "error_count": trace.get("error_count"),
            "spans": [compact_span(s, trace.get("start_ns")) for s in shown],
            "omitted_spans": len(spans) - len(shown) + int(tree.get("omitted_spans") or 0),
        }

    def get_span(self, args: GetSpanArgs) -> dict[str, Any]:
        tid = self._tid(args.trace_id)
        span = self.client.get(f"/api/v1/traces/{tid}/spans/{args.span_id.lower()}")
        events = [
            {"name": e["name"], "time": e.get("time"),
             "attributes": compact_value(e.get("attributes") or {}, 3000)}
            for e in span.get("events") or []
        ]  # fmt: skip
        return {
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
            "attributes": compact_value(span.get("attributes") or {}, 2000),
            "resource": compact_value(span.get("resource_attributes") or {}, 300),
            "events": events,
            "links": len(span.get("links") or []),
        }

    def search_spans(self, args: SearchSpansArgs) -> dict[str, Any]:
        params: dict[str, Any] = args.model_dump(
            exclude={"min_duration_ms", "attributes", "trace_id"}, exclude_none=True
        )
        params["trace_id"] = args.trace_id.lower() if args.trace_id else None
        params["attr"] = args.attributes
        if args.min_duration_ms is not None:
            params["min_duration_ns"] = int(args.min_duration_ms * 1e6)
        page = self.client.get("/api/v1/spans", params)
        rows = [
            {"trace_id": s["trace_id"], **compact_span({**s, "attributes": {}}, None)}
            for s in page["items"]
        ]
        for row, span in zip(rows, page["items"], strict=True):
            row["start_time"] = span.get("start_time")
            row.pop("attributes", None)
        return {"spans": rows, "more": page.get("next_cursor") is not None}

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
        return {"trace_id": tid, "logs": logs, "more": page.get("next_cursor") is not None}

    def _deployment(self, trace_id: str, root_span_id: str | None) -> dict[str, Any]:
        if not root_span_id:
            return {}
        span = self.client.get(f"/api/v1/traces/{trace_id}/spans/{root_span_id}")
        resource = span.get("resource_attributes") or {}
        return {k: resource[k] for k in _DEPLOY_KEYS if k in resource}

    def deploy_meta(self, args: DeployMetaArgs) -> dict[str, Any]:
        tid = self._tid(args.trace_id)
        trace = self.client.get(f"/api/v1/traces/{tid}")["trace"]
        current = self._deployment(tid, trace.get("root_span_id"))
        service = trace.get("service_name")
        earlier: list[dict[str, Any]] = []
        if service and trace.get("start_ns"):
            params = {"service": service, "until_ns": trace["start_ns"] - 1, "limit": args.history}
            for item in self.client.get("/api/v1/traces", params)["items"]:
                deployment = self._deployment(item["trace_id"], item.get("root_span_id"))
                earlier.append(
                    {"trace_id": item["trace_id"], "start_time": item.get("start_time"),
                     "errors": item.get("error_count"), **deployment}
                )  # fmt: skip
        previous = earlier[0] if earlier else None
        changed = (
            sorted(k for k in _DEPLOY_KEYS if previous.get(k) != current.get(k)) if previous else []
        )
        return {
            "trace_id": tid,
            "current": current,
            "previous_trace": previous,
            "changed_since_previous": changed,
            "earlier_traces": earlier,
        }
