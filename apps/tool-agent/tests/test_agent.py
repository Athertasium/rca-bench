"""The agent end to end against the real mock-llm (in-thread) and, where marked, Postgres."""

import json
from collections.abc import Callable
from typing import Any

import openai
import pytest
from langchain_core.messages import ToolCall
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanKind, StatusCode

from rca_mock_llm.config import Fault, Malformed, Match
from rca_mock_llm.engine import MockEngine
from rca_tool_agent.agent import Agent, AgentResult, StepLimitError
from rca_tool_agent.config import Settings
from rca_tool_agent.db import LazyStore
from rca_tool_agent.llm import ChatClient
from rca_tool_agent.tools import TOOL_ERROR_PREFIX, Toolbox

USD = "What is the total of order A-1001 in USD?"
RETURN = "Has order A-1002 been delivered, and can I still return it?"
CUSTOMER = "Who placed order A-1003?"
PERCENT = "What is 17.5% of 240?"
APOLOGY = "one of my lookups failed"
DEAD_DB = "postgresql://rca:rca@127.0.0.1:1/rca"


def ask(settings: Settings, question: str) -> AgentResult:
    with LazyStore(settings.database_url) as store:
        toolbox = Toolbox(settings, store)
        chat = ChatClient(settings, list(toolbox.tools.values()))
        return Agent(settings, chat, toolbox).run(question)


def call(name: str, **args: Any) -> ToolCall:
    return ToolCall(name=name, args=args, id=f"call-{name}", type="tool_call")


def parent_of(span: ReadableSpan, spans: Any) -> ReadableSpan:
    assert span.parent is not None
    finished: tuple[ReadableSpan, ...] = spans.get_finished_spans()
    (parent,) = [s for s in finished if s.context.span_id == span.parent.span_id]
    return parent


def faults(engine: MockEngine, *items: Fault) -> None:
    engine.replace_faults(items)


# --- no database needed ----------------------------------------------------------------


def test_calculator_question_needs_no_database(
    make_settings: Callable[..., Settings], spans: Any
) -> None:
    result = ask(make_settings(), PERCENT)
    assert result.answer == "17.5% of 240 is 42."
    assert (result.steps, result.tool_calls, result.tool_errors) == (2, ("calculator",), 0)
    assert result.input_tokens > 0 and result.output_tokens > 0
    by = spans.by_name()
    assert "connect postgresql" not in by
    (agent,) = by["invoke_agent tool-agent"]
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert agent.attributes["tool_agent.steps"] == 2
    assert agent.attributes["tool_agent.usage.input_tokens"] == result.input_tokens
    assert "gen_ai.usage.input_tokens" not in agent.attributes  # only on chat spans
    assert sum(s.attributes["gen_ai.usage.input_tokens"] for s in by["chat mock-model"]) == (
        result.input_tokens
    )
    (tool,) = by["execute_tool calculator"]
    assert tool.attributes["gen_ai.tool.name"] == "calculator"
    assert tool.attributes["gen_ai.tool.call.id"].startswith("call_")
    assert json.loads(tool.attributes["gen_ai.tool.call.result"])["result"] == 42.0
    assert tool.attributes["code.function.name"] == "rca_tool_agent.tools.Toolbox.calculator"
    assert tool.attributes["code.file.path"] == "apps/tool-agent/src/rca_tool_agent/tools.py"
    assert parent_of(tool, spans).name == "tool_agent.run_tools"
    assert parent_of(parent_of(tool, spans), spans).name == "invoke_agent tool-agent"
    chats = by["chat mock-model"]
    assert len(chats) == 2 and all(s.kind is SpanKind.CLIENT for s in chats)
    assert {parent_of(s, spans).name for s in chats} == {"tool_agent.agent_step"}
    first = chats[0].attributes
    assert first["gen_ai.response.finish_reasons"] == ("tool_calls",)
    assert first["tool_agent.llm.tool_calls"] == ("calculator",)
    assert "lookup_order" in first["tool_agent.llm.tools_offered"]
    assert '"role": "system"' in first["gen_ai.input.messages"]
    assert all(s.status.status_code is StatusCode.UNSET for s in spans.get_finished_spans())


def test_out_of_scope_question_uses_no_tools(make_settings: Callable[..., Settings]) -> None:
    result = ask(make_settings(), "Tell me a joke")
    assert result.tool_calls == () and result.steps == 1 and "only help" in result.answer


def test_capture_off_records_no_content(make_settings: Callable[..., Settings], spans: Any) -> None:
    ask(make_settings(capture_content=False), PERCENT)
    for span in spans.get_finished_spans():
        keys = set(span.attributes or {})
        assert not keys & {
            "gen_ai.input.messages",
            "gen_ai.output.messages",
            "gen_ai.tool.call.arguments",
            "gen_ai.tool.call.result",
            "tool_agent.question",
        }


def test_rate_limit_is_retried_with_one_span_per_attempt(
    make_settings: Callable[..., Settings], mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    faults(mock_llm[1], Fault(id="rl", endpoint="chat", times=1, status=429, retry_after_s=0.01))
    assert ask(make_settings(), PERCENT).answer == "17.5% of 240 is 42."
    chats = spans.by_name()["chat mock-model"]
    assert len(chats) == 3
    failed = chats[0]
    assert failed.status.status_code is StatusCode.ERROR
    assert failed.attributes["error.type"] == "429"
    assert failed.attributes["http.response.status_code"] == 429
    assert failed.attributes["tool_agent.llm.will_retry"] is True
    assert failed.attributes["tool_agent.llm.retry_delay_s"] == pytest.approx(0.01)
    assert failed.events[0].attributes["exception.escaped"] == "False"
    assert failed.attributes["tool_agent.llm.retry_after_s"] == pytest.approx(0.01)
    assert chats[1].attributes["tool_agent.llm.attempt"] == 2


def test_retry_after_capped_but_recorded(
    make_settings: Callable[..., Settings], mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    faults(mock_llm[1], Fault(id="rl", endpoint="chat", times=1, status=429, retry_after_s=30))
    ask(make_settings(llm_max_backoff_s=0.01), PERCENT)
    failed = spans.by_name()["chat mock-model"][0]
    assert failed.attributes["tool_agent.llm.retry_after_s"] == 30
    assert failed.attributes["tool_agent.llm.retry_delay_s"] == pytest.approx(0.01)


def test_bad_request_is_not_retried(
    make_settings: Callable[..., Settings], mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    faults(mock_llm[1], Fault(id="bad", endpoint="chat", status=400))
    with pytest.raises(openai.BadRequestError):
        ask(make_settings(), PERCENT)
    (chat,) = spans.by_name()["chat mock-model"]
    assert chat.attributes["error.type"] == "400"


def test_unknown_model_fails_the_run(make_settings: Callable[..., Settings], spans: Any) -> None:
    with pytest.raises(openai.NotFoundError):
        ask(make_settings(chat_model="gpt-typo"), PERCENT)
    (chat,) = spans.by_name()["chat gpt-typo"]
    assert chat.attributes["error.type"] == "404"
    assert chat.attributes["tool_agent.llm.will_retry"] is False
    assert chat.events[0].attributes["exception.escaped"] == "True"
    for name in ("tool_agent.agent_step", "invoke_agent tool-agent"):
        assert spans.by_name()[name][0].status.status_code is StatusCode.ERROR


def test_timeout_retries_then_fails(
    make_settings: Callable[..., Settings], mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    faults(mock_llm[1], Fault(id="slow", endpoint="chat", delay_ms=1500))
    with pytest.raises(openai.APITimeoutError):
        ask(make_settings(llm_timeout_s=0.2, llm_max_retries=1), PERCENT)
    chats = spans.by_name()["chat mock-model"]
    assert [s.attributes["tool_agent.llm.will_retry"] for s in chats] == [True, False]
    assert chats[-1].attributes["error.type"] == "APITimeoutError"


def test_invalid_tool_arguments_go_back_to_the_model(
    make_settings: Callable[..., Settings], mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    faults(
        mock_llm[1], Fault(id="bta", endpoint="chat", times=1, malformed=Malformed.BAD_TOOL_ARGS)
    )
    result = ask(make_settings(), PERCENT)
    assert APOLOGY in result.answer and result.tool_errors == 1
    (tool,) = spans.by_name()["execute_tool calculator"]
    assert tool.status.status_code is StatusCode.ERROR
    assert tool.attributes["error.type"] == "invalid_tool_arguments"
    assert tool.attributes["code.function.name"] == "rca_tool_agent.tools.Toolbox.calculator"
    assert tool.events[0].attributes["exception.escaped"] == "False"
    (chat,) = [
        s
        for s in spans.by_name()["chat mock-model"]
        if s.attributes.get("tool_agent.llm.invalid_tool_calls")
    ]
    assert chat.attributes["tool_agent.llm.invalid_tool_calls"] == ("calculator",)
    (agent,) = spans.by_name()["invoke_agent tool-agent"]
    assert agent.status.status_code is StatusCode.UNSET  # silent: the agent still answers
    assert agent.attributes["tool_agent.tool_errors"] == 1


def test_step_limit(make_settings: Callable[..., Settings], spans: Any) -> None:
    with pytest.raises(StepLimitError, match="after 1 steps"):
        ask(make_settings(max_steps=1), PERCENT)
    (step,) = spans.by_name()["tool_agent.agent_step"]
    assert step.status.status_code is StatusCode.ERROR
    assert step.events[0].attributes["exception.type"].endswith("StepLimitError")
    (agent,) = spans.by_name()["invoke_agent tool-agent"]
    assert agent.status.status_code is StatusCode.ERROR
    # the failed step's state never reached the graph, but what ran before is reported
    assert agent.attributes["tool_agent.steps"] == 0
    assert agent.attributes["tool_agent.tool_calls"] == ()


def test_failed_run_reports_progress(
    make_settings: Callable[..., Settings], mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    faults(mock_llm[1], Fault(id="bad", endpoint="chat", on_calls=(2,), status=400))
    with pytest.raises(openai.BadRequestError):
        ask(make_settings(), PERCENT)  # step 1 calls the calculator, step 2 fails
    (agent,) = spans.by_name()["invoke_agent tool-agent"]
    assert agent.status.status_code is StatusCode.ERROR
    assert agent.attributes["tool_agent.steps"] == 1
    assert agent.attributes["tool_agent.tool_calls"] == ("calculator",)
    assert agent.attributes["tool_agent.tool_errors"] == 0
    assert agent.attributes["tool_agent.usage.input_tokens"] > 0


def test_database_down_is_a_tool_error(make_settings: Callable[..., Settings], spans: Any) -> None:
    result = ask(make_settings(database_url=DEAD_DB), USD)
    assert APOLOGY in result.answer
    assert (result.tool_calls, result.tool_errors) == (("lookup_order",), 1)
    (connect,) = spans.by_name()["connect postgresql"]
    assert connect.status.status_code is StatusCode.ERROR and connect.kind is SpanKind.CLIENT
    # psycopg raises ConnectionTimeout (an OperationalError) for a refused port on Windows
    assert connect.attributes["error.type"] in {"OperationalError", "ConnectionTimeout"}
    assert connect.attributes["server.port"] == 1
    assert parent_of(connect, spans).name == "execute_tool lookup_order"


def test_bad_dsn_still_has_a_connect_span(
    make_settings: Callable[..., Settings], spans: Any
) -> None:
    result = ask(make_settings(database_url="not a dsn = = ="), USD)
    assert result.tool_errors == 1
    (connect,) = spans.by_name()["connect postgresql"]
    assert connect.status.status_code is StatusCode.ERROR
    assert connect.attributes["error.type"] == "ProgrammingError"


# --- tools called directly ------------------------------------------------------------


@pytest.fixture
def toolbox(make_settings: Callable[..., Settings]) -> Toolbox:
    return Toolbox(make_settings(), LazyStore(""))


def test_exchange_rate_tool(toolbox: Toolbox, spans: Any) -> None:
    msg = toolbox.execute(call("get_exchange_rate", currency="usd"))
    assert json.loads(str(msg.content)) == {
        "base": "EUR",
        "currency": "USD",
        "rate": 1.08,
        "date": "2026-11-30",
    }
    (get,) = spans.by_name()["GET"]
    assert get.kind is SpanKind.CLIENT and get.attributes["http.response.status_code"] == 200
    assert get.attributes["url.full"].endswith("/stub/fx-rates")
    assert parent_of(get, spans).name == "execute_tool get_exchange_rate"


def test_exchange_rate_api_down(
    toolbox: Toolbox, mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    faults(
        mock_llm[1], Fault(id="fx-down", endpoint="stub", match=Match(stub="fx-rates"), status=503)
    )
    msg = toolbox.execute(call("get_exchange_rate", currency="USD"))
    assert msg.status == "error" and str(msg.content).startswith(
        f"{TOOL_ERROR_PREFIX} HttpError: HTTP 503"
    )
    (get,) = spans.by_name()["GET"]
    assert get.status.status_code is StatusCode.ERROR
    assert get.attributes["error.type"] == "503"
    assert get.attributes["http.response.status_code"] == 503
    (tool,) = spans.by_name()["execute_tool get_exchange_rate"]
    assert tool.attributes["error.type"] == "HttpError"


def test_exchange_rate_url_is_redacted(
    make_settings: Callable[..., Settings], mock_llm: tuple[str, MockEngine], spans: Any
) -> None:
    base = mock_llm[0].removesuffix("/v1")  # (urllib cannot send userinfo URLs at all)
    box = Toolbox(make_settings(fx_url=f"{base}/stub/nope?api_key=s3cret"), LazyStore(""))
    msg = box.execute(call("get_exchange_rate", currency="USD"))
    assert msg.status == "error" and "HTTP 404" in str(msg.content)
    (get,) = spans.by_name()["GET"]
    assert get.attributes["url.full"].endswith("/stub/nope")
    for span in spans.get_finished_spans():
        assert "s3cret" not in json.dumps(dict(span.attributes or {}))
    assert "s3cret" not in str(msg.content)


def test_exchange_rate_unknown_currency(toolbox: Toolbox) -> None:
    msg = toolbox.execute(call("get_exchange_rate", currency="JPY"))
    assert msg.status == "error" and "no exchange rate for 'JPY'" in str(msg.content)


def test_exchange_rate_malformed_body(toolbox: Toolbox, mock_llm: tuple[str, MockEngine]) -> None:
    faults(mock_llm[1], Fault(id="junk", endpoint="stub", malformed=Malformed.INVALID_BODY))
    msg = toolbox.execute(call("get_exchange_rate", currency="USD"))
    assert msg.status == "error" and "JSONDecodeError" in str(msg.content)


@pytest.mark.parametrize(
    ("tool_call", "error_type"),
    [
        (call("calculator", expression="1/0"), "CalculatorError"),
        (call("calculator", expr="1+1"), "ValidationError"),  # schema mismatch
        (call("get_exchange_rate", currency="DOLLAR"), "ValidationError"),
        (call("delete_order", order_id="A-1001"), "LookupError"),
    ],
)
def test_tool_errors_become_results(
    toolbox: Toolbox, spans: Any, tool_call: ToolCall, error_type: str
) -> None:
    msg = toolbox.execute(tool_call)
    assert msg.status == "error" and msg.tool_call_id == tool_call["id"]
    assert str(msg.content).startswith(f"{TOOL_ERROR_PREFIX} {error_type}")
    (span,) = spans.get_finished_spans()
    assert span.name == f"execute_tool {tool_call['name']}"
    assert span.attributes["error.type"] == error_type
    assert span.status.status_code is StatusCode.ERROR


def test_search_docs(toolbox: Toolbox, spans: Any) -> None:
    msg = toolbox.execute(call("search_docs", query="return policy days"))
    results = json.loads(str(msg.content))["results"]
    assert [r["id"] for r in results] == ["returns#0", "returns#1"]  # tie -> by id
    (span,) = spans.get_finished_spans()
    assert span.attributes["tool_agent.kb.hits"] == 2


def test_search_docs_empty_kb_is_silent(
    make_settings: Callable[..., Settings], tmp_path: Any, spans: Any, caplog: Any
) -> None:
    box = Toolbox(make_settings(kb_dir=tmp_path), LazyStore(""))
    msg = box.execute(call("search_docs", query="returns"))
    assert msg.status != "error" and json.loads(str(msg.content)) == {"results": []}
    (span,) = spans.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    assert span.attributes["tool_agent.kb.sections"] == 0
    assert "found nothing" in caplog.text


# --- with Postgres -------------------------------------------------------------------


@pytest.mark.integration
def test_usd_total_three_tools(settings: Settings, spans: Any) -> None:
    result = ask(settings, USD)
    assert result.answer.startswith("Order A-1001 totals EUR 1,299.00, which is USD 1,402.92")
    assert result.tool_calls == ("lookup_order", "get_exchange_rate", "calculator")
    assert (result.steps, result.tool_errors) == (4, 0)
    by = spans.by_name()
    assert len(by["connect postgresql"]) == 1
    (select,) = by["SELECT tool_agent.orders"]
    assert select.kind is SpanKind.CLIENT
    assert select.attributes["db.response.returned_rows"] == 1
    assert select.attributes["code.function.name"] == "rca_tool_agent.db.OrderStore.get_order"
    assert parent_of(select, spans).name == "execute_tool lookup_order"
    (calc,) = by["execute_tool calculator"]
    assert json.loads(calc.attributes["gen_ai.tool.call.result"])["result"] == 1402.92
    assert len(by["tool_agent.agent_step"]) == 4 and len(by["tool_agent.run_tools"]) == 3


@pytest.mark.integration
def test_two_tools_in_one_turn(settings: Settings, spans: Any) -> None:
    result = ask(settings, RETURN)
    assert "2026-11-20" in result.answer and "[returns#0]" in result.answer
    assert result.tool_calls == ("lookup_order", "search_docs") and result.steps == 2
    (run_tools,) = spans.by_name()["tool_agent.run_tools"]
    assert run_tools.attributes["tool_agent.tool_count"] == 2


@pytest.mark.integration
def test_order_then_customer(settings: Settings, spans: Any) -> None:
    result = ask(settings, CUSTOMER)
    assert "Jun Park" in result.answer
    assert result.tool_calls == ("lookup_order", "lookup_customer")
    (select,) = spans.by_name()["SELECT tool_agent.customers"]
    assert select.attributes["db.collection.name"] == "tool_agent.customers"


@pytest.mark.integration
def test_unknown_order_is_a_tool_error(settings: Settings, spans: Any) -> None:
    box = Toolbox(settings, LazyStore(settings.database_url))
    try:
        msg = box.execute(call("lookup_order", order_id="a-9999"))
    finally:
        box._store.close()
    assert msg.status == "error" and "no order with order_id 'A-9999'" in str(msg.content)
    (select,) = spans.by_name()["SELECT tool_agent.orders"]
    assert select.attributes["db.response.returned_rows"] == 0
    assert select.status.status_code is StatusCode.UNSET  # the query itself worked
    (tool,) = spans.by_name()["execute_tool lookup_order"]
    assert tool.attributes["error.type"] == "NotFoundError"


@pytest.mark.integration
def test_missing_table_records_sqlstate(
    make_settings: Callable[..., Settings], pg_dsn: str, spans: Any
) -> None:
    box = Toolbox(make_settings(database_url=pg_dsn), LazyStore(pg_dsn))  # not seeded
    try:
        msg = box.execute(call("lookup_customer", customer_id="C-100"))
    finally:
        box._store.close()
    assert msg.status == "error" and "UndefinedTable" in str(msg.content)
    (select,) = spans.by_name()["SELECT tool_agent.customers"]
    assert select.attributes["error.type"] == "42P01"
    assert select.attributes["db.response.status_code"] == "42P01"


@pytest.mark.integration
def test_seed_is_idempotent(pg_dsn: str) -> None:
    from rca_tool_agent.db import OrderStore, connect

    with connect(pg_dsn) as conn:
        assert OrderStore(conn).seed() == (3, 3)
        assert OrderStore(conn).seed() == (3, 3)
        row = conn.execute("SELECT count(*) FROM tool_agent.orders").fetchone()
    assert row == (3,)
