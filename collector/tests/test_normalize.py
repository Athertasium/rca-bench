"""Typed facts extracted from span attributes/events (pure)."""

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from rca_collector.normalize import MAX_MESSAGE, MAX_SHORT, SpanFacts, normalize
from rca_collector.otlp.codec import JSON, decode
from rca_collector.worker.rows import spans_from_request

from .otlp_factory import fixture, python_sdk_golden


def _facts_by_name(req: ExportTraceServiceRequest) -> dict[str, SpanFacts]:
    spans, _ = spans_from_request(req)
    return {s.name: s.facts for s in spans}


def test_python_sdk_golden() -> None:
    facts = _facts_by_name(python_sdk_golden())
    tool = facts["execute_tool search"]
    assert tool.gen_ai_operation == "execute_tool"
    assert (tool.gen_ai_tool_name, tool.gen_ai_tool_call_id) == ("search", "call_1")
    assert (tool.code_filepath, tool.code_lineno, tool.code_function) == (
        "agent/tools.py",
        88,
        "search",
    )
    assert tool.exception_type == "TimeoutError"  # from the SDK's record_exception event
    assert tool.exception_message == "search timed out"
    assert (tool.service_version, tool.deployment_id, tool.deployment_environment) == (
        "2.0.1",
        "deploy-42",
        "bench",
    )
    root = facts["agent.run"]
    assert root.exception_type is None
    assert root.service_version == "2.0.1"  # resource facts apply to every span


def test_js_fixture_legacy_names() -> None:
    req = decode(fixture("js_traces.json"), JSON, ExportTraceServiceRequest)
    llm = _facts_by_name(req)["chat claude-haiku-5-5"]
    assert (llm.gen_ai_operation, llm.gen_ai_request_model) == ("chat", "claude-haiku-5-5")
    assert llm.gen_ai_input_tokens == 812  # sent as a JSON string, coerced to int
    assert llm.http_status_code == 429
    assert (llm.code_filepath, llm.code_lineno) == ("src/summarize.ts", 42)  # legacy code.*
    assert (llm.exception_type, llm.exception_message) == (
        "RateLimitError",
        "429 Too Many Requests",
    )
    assert llm.service_version == "1.4.2"


def test_current_names_win_over_legacy() -> None:
    f = normalize(
        {
            "gen_ai.provider.name": "anthropic",
            "gen_ai.system": "legacy",
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.prompt_tokens": 99,
            "code.file.path": "new.py",
            "code.filepath": "old.py",
            "http.response.status_code": 503,
            "http.status_code": 200,
        },
        {},
        (),
        "chat",
    )
    assert (f.gen_ai_provider, f.gen_ai_input_tokens, f.code_filepath, f.http_status_code) == (
        "anthropic",
        10,
        "new.py",
        503,
    )


def test_legacy_fallbacks() -> None:
    f = normalize(
        {
            "gen_ai.system": "openai",
            "gen_ai.usage.prompt_tokens": 5,
            "gen_ai.usage.completion_tokens": 7,
            "code.function": "run",
            "http.status_code": "500",
            "db.system": "postgresql",
        },
        {"deployment.environment": "staging"},
        (),
        "x",
    )
    assert (f.gen_ai_provider, f.gen_ai_input_tokens, f.gen_ai_output_tokens) == ("openai", 5, 7)
    assert (f.code_function, f.http_status_code, f.db_system) == ("run", 500, "postgresql")
    assert f.deployment_environment == "staging"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (42, 42),
        ("42", 42),
        (" 7 ", 7),
        (True, None),
        (-1, None),
        (2**40, None),
        ("x", None),
        (4.0, 4),
        (4.5, None),
    ],
)
def test_int_coercion(raw: object, expected: int | None) -> None:
    assert (
        normalize({"gen_ai.usage.output_tokens": raw}, {}, (), "x").gen_ai_output_tokens == expected
    )


def test_http_status_range_checked() -> None:
    assert normalize({"http.response.status_code": 99}, {}, (), "x").http_status_code is None
    assert normalize({"http.response.status_code": 600}, {}, (), "x").http_status_code is None


def test_text_is_capped() -> None:
    f = normalize(
        {"gen_ai.request.model": "m" * 5_000},
        {},
        (("exception", {"exception.type": "E" * 5_000, "exception.message": "x" * 50_000}),),
        "x",
    )
    assert f.gen_ai_request_model is not None and len(f.gen_ai_request_model) == MAX_SHORT
    assert f.exception_type is not None and len(f.exception_type) == MAX_SHORT
    assert f.exception_message is not None and len(f.exception_message) == MAX_MESSAGE


def test_blank_and_non_string_text_ignored() -> None:
    f = normalize({"gen_ai.request.model": "  ", "gen_ai.tool.name": 5}, {}, (), "x")
    assert (f.gen_ai_request_model, f.gen_ai_tool_name) == (None, None)


def test_tool_name_from_span_name() -> None:
    f = normalize({"gen_ai.operation.name": "execute_tool"}, {}, (), "execute_tool get_weather")
    assert f.gen_ai_tool_name == "get_weather"
    assert normalize({}, {}, (), "execute_tool get_weather").gen_ai_tool_name is None


def test_last_exception_event_wins_then_span_attributes() -> None:
    events: tuple[tuple[str, dict[str, str]], ...] = (
        ("exception", {"exception.type": "TimeoutError", "exception.message": "attempt 1"}),
        ("retry", {}),
        ("exception", {"exception.type": "RateLimitError", "exception.message": "attempt 2"}),
    )
    f = normalize({"exception.type": "Ignored"}, {}, events, "x")
    assert (f.exception_type, f.exception_message) == ("RateLimitError", "attempt 2")
    g = normalize({"exception.type": "ValueError", "error.type": "tool_error"}, {}, (), "x")
    assert (g.exception_type, g.error_type) == ("ValueError", "tool_error")


def test_finish_reasons() -> None:
    assert normalize(
        {"gen_ai.response.finish_reasons": ["stop", "length"]}, {}, (), "x"
    ).gen_ai_finish_reasons == ("stop", "length")
    assert normalize(
        {"gen_ai.response.finish_reasons": "stop"}, {}, (), "x"
    ).gen_ai_finish_reasons == ("stop",)
    assert normalize(
        {"gen_ai.response.finish_reasons": [1, "x"]}, {}, (), "x"
    ).gen_ai_finish_reasons == ("x",)
    assert normalize({}, {}, (), "x").gen_ai_finish_reasons is None


def test_empty_span_has_all_none() -> None:
    f = normalize({}, {}, (), "x")
    assert all(v is None for v in vars(f).values())


def test_openinference_llm_and_tool_spans() -> None:
    llm = normalize(
        {
            "openinference.span.kind": "LLM",
            "llm.model_name": "gpt-x",
            "llm.provider": "openai",
            "llm.token_count.prompt": 120,
            "llm.token_count.completion": 30,
        },
        {},
        (),
        "ChatOpenAI",
    )
    assert (llm.gen_ai_operation, llm.gen_ai_request_model, llm.gen_ai_provider) == (
        "chat",
        "gpt-x",
        "openai",
    )
    assert (llm.gen_ai_input_tokens, llm.gen_ai_output_tokens) == (120, 30)
    tool = normalize({"openinference.span.kind": "TOOL", "tool.name": "search"}, {}, (), "search")
    assert (tool.gen_ai_operation, tool.gen_ai_tool_name) == ("execute_tool", "search")
    chain = normalize({"openinference.span.kind": "RETRIEVER"}, {}, (), "retrieve")
    assert chain.gen_ai_operation == "retriever"


def test_openllmetry_spans() -> None:
    chat = normalize(
        {"llm.request.type": "chat", "gen_ai.request.model": "claude-haiku-5-5"}, {}, (), "x"
    )
    assert chat.gen_ai_operation == "chat"
    tool = normalize(
        {"traceloop.span.kind": "tool", "traceloop.entity.name": "get_weather"}, {}, (), "x"
    )
    assert (tool.gen_ai_operation, tool.gen_ai_tool_name) == ("execute_tool", "get_weather")
    wf = normalize({"traceloop.span.kind": "workflow"}, {}, (), "x")
    assert wf.gen_ai_operation == "workflow"


def test_first_usable_value_wins() -> None:
    f = normalize(
        {
            "http.response.status_code": "OK",  # present but unusable
            "http.status_code": 500,
            "gen_ai.request.model": "  ",
            "llm.model_name": "fallback-model",
        },
        {},
        (),
        "x",
    )
    assert (f.http_status_code, f.gen_ai_request_model) == (500, "fallback-model")


def test_escaped_exception_preferred_and_gaps_backfilled() -> None:
    events = (
        ("exception", {"exception.type": "Fatal", "exception.escaped": True}),
        ("exception", {"exception.type": "HandledRetry", "exception.message": "retried ok"}),
    )
    f = normalize({"exception.message": "fatal details"}, {}, events, "x")
    assert (f.exception_type, f.exception_message) == ("Fatal", "fatal details")


@pytest.mark.parametrize("flag", ["True", "true", True])
def test_escaped_flag_as_python_sdk_string(flag: object) -> None:
    # The OTel Python SDK's record_exception(escaped=True) stores the string "True".
    events = (
        ("exception", {"exception.type": "Fatal", "exception.escaped": flag}),
        ("exception", {"exception.type": "Later", "exception.escaped": "False"}),
    )
    assert normalize({}, {}, events, "x").exception_type == "Fatal"


def test_singular_finish_reason_alias() -> None:
    f = normalize({"gen_ai.response.finish_reason": "length"}, {}, (), "x")
    assert f.gen_ai_finish_reasons == ("length",)


def test_legacy_code_function_is_qualified() -> None:
    f = normalize({"code.function": "run", "code.namespace": "agent.Tools"}, {}, (), "x")
    assert f.code_function == "agent.Tools.run"
    g = normalize({"code.function.name": "pkg.mod.fn", "code.namespace": "ignored"}, {}, (), "x")
    assert g.code_function == "pkg.mod.fn"


def test_vcs_revision_from_resource_or_span() -> None:
    assert normalize({}, {"vcs.ref.head.revision": "abc123"}, (), "x").vcs_revision == "abc123"
    assert normalize({"git.commit.sha": "def456"}, {}, (), "x").vcs_revision == "def456"
