"""smoke/demo.py: the pure parts (OTLP replay payload, markdown and report rendering)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    sys.path.insert(0, str(ROOT / "smoke"))  # demo imports run_smoke
    spec = importlib.util.spec_from_file_location("demo", ROOT / "smoke" / "demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo"] = module
    spec.loader.exec_module(module)
    return module


demo = _load()
TRACE, ROOT_SPAN, CHILD = "a" * 32, "b" * 16, "c" * 16


def span(span_id: str, parent: str | None, **extra: Any) -> dict[str, Any]:
    return {
        "trace_id": TRACE,
        "span_id": span_id,
        "parent_span_id": parent,
        "name": f"op-{span_id[0]}",
        "kind": "client",
        "status_code": "error",
        "status_message": "boom",
        "start_ns": 10,
        "end_ns": 20,
        "attributes": {"n": 3, "ok": True, "x": 1.5, "tags": ["a", 2], "m": {"k": "v"}},
        "resource_attributes": {"service.name": "svc"},
        **extra,
    }


def test_any_value() -> None:
    assert demo.any_value(True) == {"boolValue": True}
    assert demo.any_value(7) == {"intValue": "7"}
    assert demo.any_value(None) == {"stringValue": ""}
    assert demo.any_value([1]) == {"arrayValue": {"values": [{"intValue": "1"}]}}
    kv = demo.any_value({"k": "v"})
    assert kv == {"kvlistValue": {"values": [{"key": "k", "value": {"stringValue": "v"}}]}}


def test_to_otlp_keeps_tree_status_events_and_span_logs() -> None:
    spans = [span(ROOT_SPAN, None), span(CHILD, ROOT_SPAN, status_message=None)]
    events = [{"span_id": CHILD, "name": "exception", "time_ns": 15, "attributes": {"a": "b"}}]
    logs = [
        {"span_id": CHILD, "time_ns": 16, "severity_text": "WARN", "severity_number": 13,
         "body": "no chunk"},
        {"span_id": None, "time_ns": 17, "severity_text": None, "severity_number": 9,
         "body": {"x": 1}},  # not tied to a span: left out
    ]  # fmt: skip
    payload = demo.to_otlp(spans, events, logs)
    [group] = payload["resourceSpans"]
    assert group["resource"]["attributes"][0]["key"] == "service.name"
    root, child = group["scopeSpans"][0]["spans"]
    assert "parentSpanId" not in root and child["parentSpanId"] == ROOT_SPAN
    assert root["kind"] == 3 and root["status"] == {"code": 2, "message": "boom"}
    assert child["status"] == {"code": 2}
    assert [e["name"] for e in child["events"]] == ["exception", "log"]
    log_attrs = {a["key"]: a["value"]["stringValue"] for a in child["events"][1]["attributes"]}
    assert log_attrs == {"severity": "WARN", "message": "no chunk"}
    assert root["events"] == []


def test_inline_markdown_escapes_html() -> None:
    assert demo.inline_md(r"a \_b\_ **c** `<x> \_` <script>") == (
        "a _b_ <strong>c</strong> <code>&lt;x&gt; \\_</code> &lt;script&gt;"
    )


def test_markdown_blocks() -> None:
    md = "\n".join(
        [
            "# Title",
            "## Part",
            "- one",
            "1. first",
            "   - detail",
            "2. second",
            "",
            "text",
            "---",
            "<!-- marker -->",
        ]
    )
    assert demo.markdown_html(md).split("\n") == [
        "<h1>Title</h1>",
        "<h2>Part</h2>",
        "<ul>",
        "<li>one</li>",
        "</ul>",
        "<ol>",
        "<li>first<ul><li>detail</li></ul></li>",
        "<li>second</li>",
        "</ol>",
        "<p>text</p>",
        "<hr>",
    ]
    assert demo.markdown_html("- last").endswith("</ul>")


def test_report_page_escapes_untrusted_text() -> None:
    hypothesis = {
        "category": "bad_deploy",
        "statement": "<img src=x>",
        "confidence": 0.9,
        "culprit": {"span_name": "s", "commit": "e" * 40, "file": None},
    }
    case = {
        "result": {
            "report": {
                "trace_id": TRACE,
                "root_cause": "uses `ORDER BY score`",
                "top3": [hypothesis],
                "evidence": [{"claim": "<b>x</b>", "span_ids": [CHILD]}],
                "suggested_fix": "fix",
            }
        },
        "truth": {"app": "rag-qa", "silent": True, "outcome": "wrong_output",
                  "root_cause": "truth", "culprits": [{"span": "SELECT"}]},
        "row": {"top1": True, "steps": 15, "duration_s": 149.2, "priced_as_usd": 0.0731},
        "price_as": "nvidia/model-x",
    }  # fmt: skip
    page = demo.report_html(case)
    assert "<img" not in page and "&lt;img src=x&gt;" in page and "&lt;b&gt;" in page
    assert "<code>ORDER BY score</code>" in page
    assert "commit: eeeeeeeeeeee<" in page and "file:" not in page
    assert "$0.073" in page and "at model-x prices" in page and "✓ top-1" in page


def test_load_case_rejects_unknown_fault(tmp_path: Path) -> None:
    (tmp_path / "inject").mkdir()
    (tmp_path / "run.json").write_text('{"run_id": "0123abcd"}')
    (tmp_path / "inject" / "ground_truth.json").write_text('{"runs": []}')
    with pytest.raises(demo.DemoError, match="not a valid run"):
        demo.load_case(tmp_path, "nope")
