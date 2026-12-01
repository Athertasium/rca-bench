import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from pydantic import Field

from rca_agent.context import TraceContext
from rca_agent.loop import Budget, Investigation, Investigator, dumps
from rca_agent.prompts import (
    CALL_CUT_OFF,
    FINAL_ONLY,
    NUDGE_FINAL,
    NUDGE_NO_TOOL,
    REPORT_CUT_OFF,
)
from rca_agent.report import REPORT_TOOL_NAME
from rca_agent.telemetry import AGENT_SPAN, investigated_link, setup_tracing
from rca_agent.tools import Tool, ToolBox
from rca_agent.tools.base import ToolInput
from rca_llm import (
    FakeProvider,
    LLMClient,
    Message,
    PermanentError,
    PriceTable,
    ProviderResponse,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

MODEL = "claude-haiku-5-5"
TRACE = "c" * 32
ROOT, CHILD = "a" * 16, "b" * 16
CONTEXT = TraceContext(TRACE, {ROOT: "rag-qa ask", CHILD: "rag.retrieve"}, "d" * 40, "rag-qa")


class NoArgs(ToolInput):
    pass


class LogArgs(ToolInput):
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")


def _toolbox(calls: list[str]) -> ToolBox:
    def get_trace(_: NoArgs) -> dict[str, Any]:
        calls.append("get_trace")
        return {"trace_id": TRACE, "spans": [{"span_id": CHILD, "name": "rag.retrieve"}]}

    def get_logs(args: LogArgs) -> dict[str, Any]:
        calls.append(f"get_logs {args.span_id}")
        return {"logs": [{"body": "no chunk scored above min_score=0.9"}]}

    return ToolBox([Tool("get_trace", "tree", NoArgs, get_trace),
                    Tool("get_logs", "logs", LogArgs, get_logs)])  # fmt: skip


def report(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "root_cause": "RAG_MIN_SCORE was raised to 0.9, so no chunk qualifies.",
        "top3": [
            {
                "category": "misconfiguration",
                "culprit": {"span_name": "rag.retrieve", "config_key": "RAG_MIN_SCORE"},
                "statement": "the retrieval threshold excludes every chunk",
                "span_ids": [CHILD],
                "confidence": 0.8,
            }
        ],
        "evidence": [{"claim": "retrieval returned 0 chunks", "span_ids": [CHILD]}],
        "suggested_fix": "restore min_score to 0.2",
    }
    return data | overrides


USAGE = Usage(input_tokens=1000, output_tokens=200)


def say(*blocks: Any, stop: str = "tool_use", usage: Usage = USAGE) -> ProviderResponse:
    return ProviderResponse(MODEL, tuple(blocks), stop, usage)  # type: ignore[arg-type]


def call(name: str, args: dict[str, Any], cid: str = "t1") -> ToolUseBlock:
    return ToolUseBlock(cid, name, args)


def submit(data: dict[str, Any], cid: str = "r1") -> ToolUseBlock:
    return ToolUseBlock(cid, REPORT_TOOL_NAME, data)


async def _no_sleep(_: float) -> None:
    return None


def run(
    script: list[Any], budget: Budget | None = None, calls: list[str] | None = None
) -> tuple[Investigation, FakeProvider]:
    provider = FakeProvider(script)
    client = LLMClient(provider, PriceTable.default(), sleep=_no_sleep)
    toolbox = _toolbox(calls if calls is not None else [])
    result = asyncio.run(Investigator(client, MODEL, toolbox, CONTEXT, budget).run())
    return result, provider


def _blocks(message: Message, kind: type) -> list[Any]:
    return [b for b in message.content if isinstance(b, kind)]


def test_tools_then_a_valid_report() -> None:
    calls: list[str] = []
    result, provider = run(
        [say(TextBlock("checking logs"), call("get_logs", {"span_id": CHILD})),
         say(submit(report()))],
        calls=calls,
    )  # fmt: skip
    assert result.status == "reported" and result.report is not None
    assert result.report.culprit.config_key == "RAG_MIN_SCORE"
    assert calls == ["get_trace", f"get_logs {CHILD}"]
    assert [(c.step, c.name, c.is_error) for c in result.tool_calls] == [
        (0, "get_trace", False),
        (1, "get_logs", False),
    ]
    first = provider.requests[0]
    assert TRACE in first.messages[0].content[0].text  # type: ignore[union-attr]
    assert "d" * 40 in first.messages[0].content[0].text  # type: ignore[union-attr]
    assert [t.name for t in first.tools] == ["get_trace", "get_logs", REPORT_TOOL_NAME]
    assert first.system and "root-cause" in first.system
    second = provider.requests[1].messages
    (fed_back,) = _blocks(second[-1], ToolResultBlock)
    assert fed_back.tool_use_id == "t1" and "min_score" in fed_back.content
    assert result.steps == 2 and result.report_attempts == 1
    assert result.cost.usage.input_tokens == 2000 and result.cost.cost_usd > 0


def test_a_rejected_report_is_repaired() -> None:
    bad = report(evidence=[{"claim": "made up", "span_ids": ["f" * 16]}])
    result, provider = run([say(submit(bad)), say(submit(report(), cid="r2"))])
    assert result.status == "reported" and result.report_attempts == 2
    (rejection,) = _blocks(provider.requests[1].messages[-1], ToolResultBlock)
    assert rejection.is_error and "evidence.0.span_ids" in rejection.content
    assert result.problems == ()


def test_gives_up_after_max_report_attempts() -> None:
    bad = report(top3=[])
    result, _ = run([say(submit(bad)), say(submit(bad)), say(submit(bad))])
    assert result.status == "invalid_report" and result.report is None
    assert result.report_attempts == 3 and result.problems
    assert any("top3" in p for p in result.problems)


def test_the_report_defaults_to_the_investigated_trace() -> None:
    result, _ = run([say(submit(report()))])
    assert result.report is not None and result.report.trace_id == TRACE
    wrong, _ = run([say(submit(report(trace_id="e" * 32))), say(submit(report()))])
    assert wrong.status == "reported" and wrong.report_attempts == 2


def test_plain_text_gets_a_nudge() -> None:
    result, provider = run([say(TextBlock("I think it's the DB"), stop="end_turn"),
                            say(submit(report()))])  # fmt: skip
    assert result.status == "reported"
    last = provider.requests[1].messages[-1]
    assert last.role == "user" and _blocks(last, TextBlock)[0].text == NUDGE_NO_TOOL


def test_a_cut_off_report_asks_for_a_shorter_one() -> None:
    partial = {"root_cause": "x"}
    result, provider = run([say(submit(partial), stop="max_tokens"), say(submit(report()))])
    (cut,) = _blocks(provider.requests[1].messages[-1], ToolResultBlock)
    assert cut.is_error and cut.content == REPORT_CUT_OFF
    assert result.status == "reported" and result.report_attempts == 1


def test_a_complete_report_in_a_cut_off_turn_is_used() -> None:
    result, _ = run([say(submit(report()), TextBlock("trailing"), stop="max_tokens")])
    assert result.status == "reported"


def test_tool_calls_in_a_cut_off_turn_are_not_run() -> None:
    calls: list[str] = []
    result, provider = run(
        [say(call("get_logs", {"span_id": CHILD}), stop="max_tokens"), say(submit(report()))],
        calls=calls,
    )
    (cut,) = _blocks(provider.requests[1].messages[-1], ToolResultBlock)
    assert cut.is_error and cut.content == CALL_CUT_OFF and calls == ["get_trace"]
    assert result.status == "reported"


def test_final_mode_keeps_asking_for_the_report() -> None:
    talk = say(TextBlock("thinking"), stop="end_turn")
    result, provider = run([talk, talk, talk], Budget(max_steps=3, final_steps=2))
    assert result.status == "budget_exhausted"
    for request in provider.requests[1:]:
        assert _blocks(request.messages[-1], TextBlock)[0].text == NUDGE_FINAL


def test_a_cost_budget_needs_a_priced_model() -> None:
    client = LLMClient(FakeProvider([]), PriceTable.default())
    with pytest.raises(ValueError, match="priced model"):
        Investigator(client, "unpriced-model", _toolbox([]), CONTEXT, Budget(max_cost_usd=1.0))


def test_unexpected_errors_keep_the_spend() -> None:
    result, _ = run([say(call("get_logs", {"span_id": CHILD})), KeyError("boom")])
    assert result.status == "internal_error" and "KeyError" in (result.error or "")
    assert result.steps == 1 and result.cost.calls == 1


def test_non_object_tool_input_is_an_error_result() -> None:
    bad = ToolUseBlock("t1", "get_logs", ["not", "an", "object"])  # type: ignore[arg-type]
    result, provider = run([say(bad), say(submit(report()))])
    (fed,) = _blocks(provider.requests[1].messages[-1], ToolResultBlock)
    assert fed.is_error and result.status == "reported"
    assert result.tool_calls[1].arguments == {"_invalid": "['not', 'an', 'object']"}


def _keeps_calling(n: int) -> list[Any]:
    return [say(call("get_logs", {"span_id": CHILD}, cid=f"t{i}")) for i in range(n)]


def test_step_budget_forces_the_report_then_stops() -> None:
    calls: list[str] = []
    budget = Budget(max_steps=4, final_steps=2)
    result, provider = run(_keeps_calling(4), budget, calls)
    assert result.status == "budget_exhausted" and result.error == "step budget"
    assert result.steps == 4 and calls.count(f"get_logs {CHILD}") == 2  # steps 3-4 refused
    nudged = provider.requests[2].messages[-1]
    assert _blocks(nudged, TextBlock)[0].text == NUDGE_FINAL
    (refused,) = _blocks(provider.requests[3].messages[-1], ToolResultBlock)
    assert refused.is_error and refused.content == FINAL_ONLY
    assert not _blocks(provider.requests[3].messages[-1], TextBlock)  # nudged only once


def test_the_report_is_still_accepted_in_the_final_steps() -> None:
    budget = Budget(max_steps=3, final_steps=2)
    result, _ = run([*_keeps_calling(1), say(submit(report()))], budget)
    assert result.status == "reported" and result.steps == 2


def test_token_budget_stops_before_a_call_that_would_overshoot() -> None:
    budget = Budget(max_tokens=3000, final_fraction=0.5)
    result, provider = run(_keeps_calling(3), budget)
    assert result.status == "budget_exhausted" and result.error == "token/cost budget"
    # 1200 tokens per call: after 1 call, 1200 + ~1200 projected -> final; after 2,
    # 2400 + ~1200 would exceed 3000 -> stop before the third call
    assert result.steps == 2 and len(provider.requests) == 2
    assert _blocks(provider.requests[1].messages[-1], TextBlock)[0].text == NUDGE_FINAL


def test_cost_budget() -> None:
    big = Usage(input_tokens=100_000, output_tokens=10_000)
    script = [say(call("get_logs", {"span_id": CHILD}), usage=big)] * 5
    result, _ = run(script, Budget(max_cost_usd=0.02))
    assert result.status == "budget_exhausted" and result.steps < 5


def test_llm_errors_end_the_run_with_what_was_spent() -> None:
    result, _ = run([say(call("get_logs", {"span_id": CHILD})), PermanentError("bad key")])
    assert result.status == "llm_error" and "bad key" in (result.error or "")
    assert result.steps == 1 and result.cost.calls == 1


def test_tool_errors_are_fed_back_not_raised() -> None:
    result, provider = run([say(call("get_logs", {"span_id": "nope"}), call("nope", {}, "t2")),
                            say(submit(report()))])  # fmt: skip
    results = _blocks(provider.requests[1].messages[-1], ToolResultBlock)
    assert [r.is_error for r in results] == [True, True]
    assert "invalid arguments" in results[0].content and "unknown tool" in results[1].content
    assert result.status == "reported"


def test_result_serializes() -> None:
    result, _ = run([say(submit(report()))])
    data = json.loads(dumps(result))
    assert data["status"] == "reported" and data["report"]["category"] == "misconfiguration"
    assert data["tool_calls"][0]["name"] == "get_trace" and data["cost"]["calls"] == 1


def test_an_unreadable_trace_is_a_setup_error() -> None:
    def broken(_: NoArgs) -> dict[str, Any]:
        raise RuntimeError("query API down")

    box = ToolBox([Tool("get_trace", "tree", NoArgs, broken)])
    client = LLMClient(FakeProvider([]), PriceTable.default(), sleep=_no_sleep)
    with pytest.raises(RuntimeError, match="cannot read the trace"):
        asyncio.run(Investigator(client, MODEL, box, CONTEXT).run())


@pytest.mark.parametrize(
    "make",
    [
        lambda: Budget(max_steps=0),
        lambda: Budget(max_report_attempts=0),
        lambda: Budget(max_cost_usd=0),
        lambda: Budget(max_steps=2, final_steps=2),
        lambda: Budget(final_fraction=0),
    ],
)
def test_budget_validation(make: Callable[[], Budget]) -> None:
    with pytest.raises(ValueError):
        make()


def test_report_tool_name_is_reserved() -> None:
    box = ToolBox([Tool(REPORT_TOOL_NAME, "x", NoArgs, lambda _: {})])
    client = LLMClient(FakeProvider([]), PriceTable.default())
    with pytest.raises(ValueError, match="reserved"):
        Investigator(client, MODEL, box, CONTEXT)


# --- self-instrumentation (4.4) ---------------------------------------------------------

CONTEXT_WITH_ROOT = replace(CONTEXT, root_span_id=ROOT)


def traced_run(script: list[Any]) -> tuple[Investigation, list[ReadableSpan]]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    client = LLMClient(FakeProvider(script), PriceTable.default(), sleep=_no_sleep)
    investigator = Investigator(
        client, MODEL, _toolbox([]), CONTEXT_WITH_ROOT, tracer_provider=provider
    )
    result = asyncio.run(investigator.run())
    provider.shutdown()
    return result, list(exporter.get_finished_spans())


def _by_name(spans: list[ReadableSpan]) -> dict[str, list[ReadableSpan]]:
    out: dict[str, list[ReadableSpan]] = {}
    for span in spans:
        out.setdefault(span.name, []).append(span)
    return out


def test_an_investigation_is_one_trace() -> None:
    bad = report(evidence=[{"claim": "x", "span_ids": ["f" * 16]}])
    result, spans = traced_run([
        say(call("get_logs", {"span_id": CHILD})),
        say(submit(bad)),
        say(submit(report(), cid="r2")),
    ])  # fmt: skip
    names = _by_name(spans)
    (root,) = names[AGENT_SPAN]
    assert len(names[f"chat {MODEL}"]) == 3
    assert len(names["execute_tool get_trace"]) == 1 and len(names["execute_tool get_logs"]) == 1
    assert len(names["execute_tool submit_report"]) == 2
    assert {s.context.trace_id for s in spans} == {root.context.trace_id}
    assert all(s.parent and s.parent.span_id == root.context.span_id for s in spans if s != root)
    assert result.agent_trace_id == f"{root.context.trace_id:032x}"

    attrs = root.attributes or {}
    assert attrs["rca.status"] == "reported" and attrs["rca.steps"] == 3
    assert attrs["rca.investigated.trace_id"] == TRACE
    assert attrs["rca.total_cost_usd"] == round(result.cost.cost_usd, 6) > 0
    assert attrs["rca.usage.input_tokens"] == result.cost.usage.total_input_tokens
    assert "gen_ai.usage.input_tokens" not in attrs and "rca.cost_usd" not in attrs
    assert attrs["rca.report.category"] == "misconfiguration"
    assert root.status.status_code == StatusCode.UNSET
    (link,) = root.links
    assert f"{link.context.trace_id:032x}" == TRACE and f"{link.context.span_id:016x}" == ROOT


def test_chat_and_tool_spans_carry_usage_and_results() -> None:
    bad = report(top3=[])
    _, spans = traced_run([say(call("get_logs", {"span_id": "x"})), say(submit(bad)),
                           say(submit(report(), cid="r2"))])  # fmt: skip
    names = _by_name(spans)
    chat = names[f"chat {MODEL}"][0]
    assert chat.kind == SpanKind.CLIENT
    attrs = chat.attributes or {}
    assert attrs["gen_ai.usage.input_tokens"] == 1000 and attrs["gen_ai.usage.output_tokens"] == 200
    assert attrs["gen_ai.response.finish_reasons"] == ("tool_use",)
    cost = attrs["rca.cost_usd"]
    assert attrs["rca.llm.tool_calls"] == ("get_logs",) and isinstance(cost, float) and cost > 0
    tool = names["execute_tool get_logs"][0]
    assert tool.status.status_code == StatusCode.UNSET  # bad arguments, handled
    assert (tool.attributes or {})["rca.tool.is_error"] is True
    assert (tool.attributes or {})["gen_ai.tool.call.id"] == "t1"
    rejected, accepted = names["execute_tool submit_report"]
    assert (rejected.attributes or {})["rca.report.valid"] is False
    assert rejected.status.status_code == StatusCode.UNSET
    assert (accepted.attributes or {})["rca.report.valid"] is True


def test_failed_investigations_are_error_spans() -> None:
    result, spans = traced_run([say(call("get_logs", {"span_id": CHILD})), PermanentError("x")])
    names = _by_name(spans)
    (root,) = names[AGENT_SPAN]
    assert result.status == "llm_error" and root.status.status_code == StatusCode.ERROR
    assert (root.attributes or {})["error.type"] == "llm_error"
    failed_chat = names[f"chat {MODEL}"][1]
    assert failed_chat.status.status_code == StatusCode.ERROR
    assert any(e.name == "exception" for e in failed_chat.events)


def test_without_a_provider_nothing_is_traced() -> None:
    client = LLMClient(FakeProvider([say(submit(report()))]), PriceTable.default())
    result = asyncio.run(Investigator(client, MODEL, _toolbox([]), CONTEXT).run())
    assert result.status == "reported" and result.agent_trace_id is None


def test_setup_tracing_exports_otlp_to_the_collector(http_server: Any) -> None:
    http_server.route = lambda method, path, query, body: (200, {})
    provider = setup_tracing(http_server.url + "/")
    provider.get_tracer("t").start_span("hello").end()
    provider.shutdown()
    method, path, _, _, headers = http_server.requests[0]
    assert (method, path) == ("POST", "/v1/traces")
    lowered = {k.lower(): v for k, v in headers.items()}
    assert lowered["content-type"] == "application/x-protobuf"


@pytest.mark.parametrize("root_span_id", [None, ROOT])
def test_link_only_when_the_root_is_known(root_span_id: str | None) -> None:
    links = investigated_link(replace(CONTEXT, root_span_id=root_span_id))
    assert len(links) == (1 if root_span_id else 0)


def test_telemetry_failures_never_change_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise ValueError("bad attribute")

    bad_root = replace(CONTEXT, root_span_id="not-hex")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    client = LLMClient(FakeProvider([say(call("get_logs", {"span_id": CHILD})),
                                     say(submit(report()))]), PriceTable.default())  # fmt: skip
    from opentelemetry.sdk.trace import Span as SdkSpan

    monkeypatch.setattr(SdkSpan, "set_attributes", boom)
    investigator = Investigator(client, MODEL, _toolbox([]), bad_root, tracer_provider=provider)
    result = asyncio.run(investigator.run())
    assert result.status == "reported" and len(result.tool_calls) == 2
