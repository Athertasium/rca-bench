import json
from typing import Any

import pytest

from rca_agent.tools import ToolError
from rca_agent.tools.traces import (
    DeployMetaArgs,
    GetLogsArgs,
    GetSpanArgs,
    GetTraceArgs,
    QueryClient,
    SearchSpansArgs,
    TraceTools,
)
from rca_collector.query.models import (
    LogEntry,
    Page,
    SpanDetail,
    SpanSummary,
    TraceSummary,
    TraceTree,
)

TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
OLD = "5bf92f3577b34da6a3ce929d0e0e4736"
ROOT, CHILD = "00f067aa0ba902b7", "53995c3f42cd8ad8"
T0 = 1_764_000_000_000_000_000


def _span(span_id: str, name: str, parent: str | None, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "trace_id": TRACE, "span_id": span_id, "parent_span_id": parent, "name": name,
        "kind": "internal", "status_code": "unset", "status_message": None,
        "service_name": "rag-qa", "start_ns": T0, "end_ns": T0 + 5_000_000,
        "duration_ns": 5_000_000, "start_time": "2025-11-24T16:00:00.000000000Z", "facts": {},
    }  # fmt: skip
    return base | extra


ROOT_SPAN = _span(
    ROOT,
    "rag-qa ask",
    None,
    depth=0,
    child_count=1,
    is_orphan=False,
    parent_omitted=False,
    attributes={"rag.scenario": "warranty"},
    events=[],
)
CHILD_SPAN = _span(
    CHILD, "rag.retrieve", ROOT, depth=1, child_count=0, is_orphan=False, parent_omitted=False,
    start_ns=T0 + 1_000_000, status_code="error", status_message="boom " * 100,
    facts={"code_filepath": "apps/rag-qa/src/rca_rag_qa/pipeline.py", "code_lineno": 101},
    attributes={"rag.retrieved_count": 0, "rag.min_score": 0.9, "gen_ai.input.messages": "x" * 500},
    events=[{"event_index": 0, "name": "exception", "time_ns": T0, "time": None,
             "dropped_attributes_count": 0,
             "attributes": {"exception.type": "ValueError", "exception.message": "m" * 400,
                            "exception.escaped": "True", "exception.stacktrace": "s" * 5000}}],
)  # fmt: skip
TREE_SUMMARY: dict[str, Any] = {
    "trace_id": TRACE, "service_name": "rag-qa", "root_span_id": ROOT,
    "root_span_name": "rag-qa ask", "start_ns": T0, "end_ns": T0 + 9_000_000,
    "duration_ns": 9_000_000, "start_time": "2025-11-24T16:00:00.000000000Z",
    "span_count": 2, "error_count": 1,
}  # fmt: skip
TREE: dict[str, Any] = {
    "trace": TREE_SUMMARY, "spans": [ROOT_SPAN, CHILD_SPAN], "truncated": False,
    "omitted_spans": 0,
}  # fmt: skip


def _detail(trace_id: str, span: dict[str, Any], resource: dict[str, Any]) -> dict[str, Any]:
    keep = {k: v for k, v in span.items() if k not in ("depth", "child_count", "is_orphan",
                                                       "parent_omitted")}  # fmt: skip
    return keep | {
        "trace_id": trace_id, "scope_name": "rca_rag_qa", "scope_version": "1.0.0",
        "trace_state": None, "resource_attributes": resource, "links": [],
        "dropped_attributes_count": 0, "dropped_events_count": 0, "dropped_links_count": 0,
    }  # fmt: skip


RESOURCE_NOW = {"service.name": "rag-qa", "service.version": "1.1.0",
                "deployment.id": "rag-qa-2026-11-24.1", "vcs.ref.head.revision": "abc123",
                "telemetry.sdk.language": "python"}  # fmt: skip
RESOURCE_OLD = {
    "service.name": "rag-qa",
    "service.version": "1.0.0",
    "deployment.id": "rag-qa-2026-11-16.1",
    "vcs.ref.head.revision": "def456",
}
OLD_SUMMARY: dict[str, Any] = {
    **TREE_SUMMARY, "trace_id": OLD, "start_ns": T0 - 10**9, "error_count": 0,
    "start_time": "2025-11-24T15:59:59.000000000Z",
}  # fmt: skip
LOG = {"id": 1, "time_ns": T0, "observed_time_ns": T0, "time": "2025-11-24T16:00:00.000000000Z",
       "severity_number": 13, "severity_text": "WARNING", "body": "no chunk reached " + "x" * 900,
       "trace_id": TRACE, "span_id": CHILD, "service_name": "rag-qa", "scope_name": "rca_rag_qa",
       "attributes": {"code.function.name": "retrieve", "big": "y" * 400}}  # fmt: skip


def test_fixtures_match_the_query_api_models() -> None:
    """The canned responses are exactly what the collector's query API serves."""
    TraceTree.model_validate(TREE)
    SpanDetail.model_validate(_detail(TRACE, CHILD_SPAN, RESOURCE_NOW))
    Page[SpanSummary].model_validate(
        {"items": [_span(CHILD, "rag.retrieve", ROOT)], "next_cursor": None}
    )
    Page[TraceSummary].model_validate({"items": [OLD_SUMMARY], "next_cursor": "c"})
    Page[LogEntry].model_validate({"items": [LOG], "next_cursor": None})


class FakeClient(QueryClient):
    def __init__(self, routes: dict[str, Any]) -> None:
        super().__init__("http://unused")
        self.routes = routes
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self.calls.append((path, params or {}))
        if path not in self.routes:
            raise ToolError(f"not found: {path}")
        return self.routes[path]


def _tools(**routes: Any) -> tuple[TraceTools, FakeClient]:
    client = FakeClient(routes)
    return TraceTools(client, TRACE.upper()), client


def test_get_trace_is_compact() -> None:
    tools, client = _tools(**{f"/api/v1/traces/{TRACE}": TREE})
    out = tools.get_trace(GetTraceArgs())
    assert client.calls[0][0] == f"/api/v1/traces/{TRACE}"  # default: the investigated trace
    assert (out["span_count"], out["error_count"], out["duration_ms"]) == (2, 1, 9.0)
    root, child = out["spans"]
    assert root["attributes"] == {"rag.scenario": "warranty"} and "parent_span_id" not in root
    assert child["start_ms"] == 1.0 and child["duration_ms"] == 5.0 and child["status"] == "error"
    assert child["attributes"] == {"rag.min_score": 0.9, "rag.retrieved_count": 0}
    assert child["omitted_attributes"] == ["gen_ai.input.messages"]
    assert child["facts"]["code_lineno"] == 101
    assert child["exceptions"][0]["type"] == "ValueError"
    assert len(child["exceptions"][0]["message"]) < 330 and "more chars" in child["status_message"]
    assert out["omitted_spans"] == 0


def test_get_trace_limits_spans() -> None:
    tools, _ = _tools(**{f"/api/v1/traces/{TRACE}": {**TREE, "omitted_spans": 3}})
    out = tools.get_trace(GetTraceArgs(max_spans=1))
    assert len(out["spans"]) == 1 and out["omitted_spans"] == 4


def test_get_span_returns_everything_clipped() -> None:
    path = f"/api/v1/traces/{TRACE}/spans/{CHILD}"
    tools, _ = _tools(**{path: _detail(TRACE, CHILD_SPAN, RESOURCE_NOW)})
    out = tools.get_span(GetSpanArgs(span_id=CHILD.upper()))
    assert out["attributes"]["gen_ai.input.messages"] == "x" * 500  # full, below the clip
    stack = out["events"][0]["attributes"]["exception.stacktrace"]
    assert "chars omitted" in stack and len(stack) < 3100
    assert out["resource"]["service.version"] == "1.1.0" and out["links"] == 0


def test_search_spans_maps_arguments() -> None:
    page = {"items": [_span(CHILD, "rag.retrieve", ROOT, status_code="error")], "next_cursor": "n"}
    tools, client = _tools(**{"/api/v1/spans": page})
    args = SearchSpansArgs(trace_id=TRACE.upper(), status="error", min_duration_ms=1.5,
                           attributes=["rag.retrieved_count=0"], limit=5)  # fmt: skip
    out = tools.search_spans(args)
    params = client.calls[0][1]
    assert params["trace_id"] == TRACE and params["min_duration_ns"] == 1_500_000
    assert params["attr"] == ["rag.retrieved_count=0"] and params["limit"] == 5
    assert "min_duration_ms" not in params and "attributes" not in params
    row = out["spans"][0]
    assert row["trace_id"] == TRACE and row["status"] == "error" and "attributes" not in row
    assert out["more"] is True


def test_get_logs() -> None:
    path = f"/api/v1/traces/{TRACE}/logs"
    tools, client = _tools(**{path: {"items": [LOG], "next_cursor": None}})
    out = tools.get_logs(GetLogsArgs(span_id=CHILD, min_severity=13))
    assert client.calls[0][1] == {"span_id": CHILD, "min_severity": 13, "limit": 50}
    entry = out["logs"][0]
    assert entry["severity"] == "WARNING" and "more chars" in entry["body"]
    assert entry["attributes"] == {"code.function.name": "retrieve"}  # long ones dropped


def test_deploy_meta_compares_with_the_previous_trace() -> None:
    tools, client = _tools(**{
        f"/api/v1/traces/{TRACE}": TREE,
        f"/api/v1/traces/{TRACE}/spans/{ROOT}": _detail(TRACE, ROOT_SPAN, RESOURCE_NOW),
        "/api/v1/traces": {"items": [OLD_SUMMARY], "next_cursor": None},
        f"/api/v1/traces/{OLD}/spans/{ROOT}": _detail(OLD, ROOT_SPAN, RESOURCE_OLD),
    })  # fmt: skip
    out = tools.deploy_meta(DeployMetaArgs(history=5))
    assert out["current"] == {
        "service.name": "rag-qa",
        "service.version": "1.1.0",
        "deployment.id": "rag-qa-2026-11-24.1",
        "vcs.revision": "abc123",
    }
    assert out["previous_trace"]["trace_id"] == OLD
    assert out["changed_since_previous"] == [
        "deployment.id",
        "service.version",
        "vcs.revision",
    ]
    listing = next(c for c in client.calls if c[0] == "/api/v1/traces")[1]
    assert listing == {"service": "rag-qa", "until_ns": T0 - 1, "limit": 5}


def test_deploy_meta_without_history() -> None:
    tools, _ = _tools(**{
        f"/api/v1/traces/{TRACE}": TREE,
        f"/api/v1/traces/{TRACE}/spans/{ROOT}": _detail(TRACE, ROOT_SPAN, RESOURCE_NOW),
        "/api/v1/traces": {"items": [], "next_cursor": None},
    })  # fmt: skip
    out = tools.deploy_meta(DeployMetaArgs())
    assert out["previous_trace"] is None and out["changed_since_previous"] == []


# --- the HTTP client --------------------------------------------------------------------------


def test_query_client_over_http(http_server: Any) -> None:
    def route(method: str, path: str, query: dict[str, list[str]], body: Any) -> tuple[int, Any]:
        if path == "/api/v1/spans":
            return 200, {"query": query}
        if path == "/boom":
            return 503, {"detail": "database unavailable"}
        return 404, {"detail": "trace not found"}

    http_server.route = route
    client = QueryClient(http_server.url + "/")
    out = client.get("/api/v1/spans", {"attr": ["a=1", "b=2"], "status": "error", "name": None})
    assert out["query"] == {"attr": ["a=1", "b=2"], "status": ["error"]}
    with pytest.raises(ToolError, match="not found: /api/v1/traces/x"):
        client.get("/api/v1/traces/x")
    with pytest.raises(ToolError, match=r"answered 503 .*database unavailable"):
        client.get("/boom")
    with pytest.raises(ToolError, match="query API unavailable"):
        QueryClient("http://127.0.0.1:9", timeout_s=2).get("/x")
    assert json.dumps(out)  # plain JSON


def test_get_span_keeps_the_end_of_a_stack_trace_and_events_before_attributes() -> None:
    stack = "Traceback\n" + "  frame\n" * 1000 + "ValueError: the real cause"
    event = {
        "name": "exception",
        "time": "t",
        "time_ns": T0,
        "attributes": {"exception.type": "ValueError", "exception.stacktrace": stack},
    }
    huge = {f"gen_ai.prompt.{i}": "p" * 1900 for i in range(10)}
    detail = {**_detail(TRACE, CHILD_SPAN, RESOURCE_NOW), "events": [event],
              "attributes": {**huge, "rag.min_score": 0.9}}  # fmt: skip
    tools, _ = _tools(**{f"/api/v1/traces/{TRACE}/spans/{CHILD}": detail})
    out = tools.get_span(GetSpanArgs(span_id=CHILD))
    kept = out["events"][0]["attributes"]["exception.stacktrace"]
    assert kept.startswith("Traceback") and kept.endswith("ValueError: the real cause")
    assert out["attributes"]["rag.min_score"] == 0.9  # short ones always fit
    assert out["omitted_attributes"] and len(json.dumps(out)) < 12_000
    assert list(out).index("events") < list(out).index("attributes")


def test_list_budget_skips_an_oversized_item() -> None:
    from rca_agent.tools.traces import _within_budget

    items = [{"a": "x" * 50}, {"b": "y" * 5000}, {"c": "z" * 50}]
    assert _within_budget(items, budget=500, limit=10) == [items[0], items[2]]
