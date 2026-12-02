"""Mapping tests for the OpenRouter adapter — no network."""

import json
from types import SimpleNamespace
from typing import Any

import httpx2 as httpx
import openai
import pytest

from rca_llm import (
    CompletionRequest,
    LLMSettings,
    LLMTimeoutError,
    Message,
    PermanentError,
    PriceTable,
    RateLimitError,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    TransientError,
    Usage,
    build_client,
)
from rca_llm.providers.openrouter import (
    KEY_NAMES,
    OpenRouterProvider,
    build_params,
    map_error,
    parse_response,
)

FREE = "nvidia/nemotron-3-ultra-550b-a55b:free"
NS = SimpleNamespace


def _raw(**message: Any) -> Any:
    msg = NS(**{"content": None, "tool_calls": None, **message})
    usage = NS(prompt_tokens=100, completion_tokens=20,
               prompt_tokens_details=NS(cached_tokens=40))  # fmt: skip
    return NS(model=FREE, choices=[NS(message=msg, finish_reason="stop")], usage=usage)


def _call(arguments: str | None) -> Any:
    return NS(id="t1", function=NS(name="get_span", arguments=arguments))


def test_build_params() -> None:
    req = CompletionRequest(
        model=FREE,
        system="be precise",
        messages=(
            Message.user("why?"),
            Message("assistant", (TextBlock("hm"), ToolUseBlock("t1", "get_span", {"id": "a"}))),
            Message(
                "user",
                (TextBlock("report now"), ToolResultBlock("t1", "no such span", is_error=True)),
            ),
            Message.assistant("done"),
        ),
        tools=(ToolSpec("get_span", "Fetch a span", {"type": "object"}),),
        max_tokens=256,
        temperature=0.0,
        stop_sequences=("STOP",),
    )
    p = build_params(req)
    assert [m["role"] for m in p["messages"]] == [
        "system", "user", "assistant", "tool", "user", "assistant",
    ]  # fmt: skip
    call = p["messages"][2]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"id": "a"}
    assert p["messages"][3] == {
        "role": "tool", "tool_call_id": "t1", "content": "ERROR: no such span",
    }  # fmt: skip
    assert "tool_calls" not in p["messages"][5]
    assert p["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert (p["max_tokens"], p["temperature"], p["stop"]) == (256, 0.0, ["STOP"])


def test_parse_response() -> None:
    raw = _raw(content="ok", tool_calls=[_call('{"id": "a"}')])
    raw.choices[0].finish_reason = "tool_calls"
    r = parse_response(raw, FREE)
    assert r.content == (TextBlock("ok"), ToolUseBlock("t1", "get_span", {"id": "a"}))
    assert r.stop_reason == "tool_use"
    assert r.usage == Usage(input_tokens=60, output_tokens=20, cache_read_tokens=40)
    raw.choices[0].finish_reason = "length"
    raw.usage = None
    cut = parse_response(raw, FREE)
    assert cut.stop_reason == "max_tokens" and cut.usage == Usage()


@pytest.mark.parametrize("text", ["{broken", "[1]"])
def test_broken_tool_arguments_are_passed_on_for_rejection(text: str) -> None:
    block = parse_response(_raw(tool_calls=[_call(text)]), FREE).content[0]
    assert isinstance(block, ToolUseBlock) and block.input == {"_invalid_arguments": text}
    empty = parse_response(_raw(tool_calls=[_call("")]), FREE).content[0]
    assert isinstance(empty, ToolUseBlock) and empty.input == {}


def test_free_variant_is_not_priced_as_paid() -> None:
    raw = _raw(content="x")
    raw.model = FREE.removesuffix(":free")
    assert parse_response(raw, FREE).model == FREE
    prices = PriceTable.default()
    usage = Usage(input_tokens=1_000_000)
    assert prices.cost(FREE, usage) == 0
    assert prices.cost(FREE.removesuffix(":free"), usage) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ({"code": 429, "message": "slow"}, RateLimitError),
        ({"code": 502, "message": "bad"}, TransientError),
        ({"code": 400, "message": "bad"}, PermanentError),
        ("odd", TransientError),
    ],
)
def test_error_bodies(error: Any, expected: type[Exception]) -> None:
    with pytest.raises(expected):
        parse_response(NS(error=error, choices=None), FREE)


def test_unusable_bodies_are_transient() -> None:
    with pytest.raises(TransientError, match="without choices"):
        parse_response(NS(choices=[]), FREE)
    raw = _raw()
    raw.choices[0].finish_reason = "error"
    with pytest.raises(TransientError):
        parse_response(raw, FREE)


def _status(status: int, retry_after: str = "7") -> Any:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(status, headers={"retry-after": retry_after}, request=req)
    return openai.APIStatusError("boom", response=resp, body=None)


def test_map_error() -> None:
    limited = map_error(_status(429))
    assert isinstance(limited, RateLimitError) and limited.retry_after_s == 7
    odd = map_error(_status(429, "soon"))
    assert isinstance(odd, RateLimitError) and odd.retry_after_s is None
    assert isinstance(map_error(_status(408)), LLMTimeoutError)
    assert isinstance(map_error(_status(503)), TransientError)
    assert isinstance(map_error(_status(401)), PermanentError)
    req = httpx.Request("POST", "https://x.test")
    assert isinstance(map_error(openai.APITimeoutError(req)), LLMTimeoutError)
    assert isinstance(map_error(openai.APIConnectionError(request=req)), TransientError)
    assert isinstance(map_error(openai.APIError("x", req, body=None)), TransientError)


async def test_complete_maps_sdk_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenRouterProvider(api_key="k")
    req = CompletionRequest(model=FREE, messages=(Message.user("hi"),))
    outcome: Any = _raw(content="hello")

    async def create(**_: Any) -> Any:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    assert (await provider.complete(req)).content == (TextBlock("hello"),)
    outcome = _status(429)
    with pytest.raises(RateLimitError):
        await provider.complete(req)
    outcome = json.JSONDecodeError("x", "", 0)
    with pytest.raises(TransientError):
        await provider.complete(req)
    await provider.aclose()


def test_settings_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*KEY_NAMES, "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_TOTAL_TIMEOUT_S", "600")
    settings = LLMSettings.from_env()
    assert settings.model == FREE and settings.total_timeout_s == 600
    with pytest.raises(PermanentError, match="OPENROUTER_API_KEY"):
        build_client(settings)
    monkeypatch.setenv("OPENROUTER_KEY", "k")
    client = build_client(settings)
    assert isinstance(client.provider, OpenRouterProvider) and client.total_timeout_s == 600
