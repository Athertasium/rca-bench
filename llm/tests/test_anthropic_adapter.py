"""Mapping tests for the Anthropic adapter — no network."""

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from rca_llm import (
    CompletionRequest,
    LLMTimeoutError,
    Message,
    PermanentError,
    RateLimitError,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    TransientError,
    Usage,
)
from rca_llm.providers.anthropic import (
    AnthropicProvider,
    build_params,
    map_error,
    parse_response,
)


def _status_error(cls: type[anthropic.APIStatusError], status: int, headers: dict[str, str]) -> Any:
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(status, headers=headers, request=req)
    return cls("boom", response=resp, body=None)


def test_build_params_full() -> None:
    req = CompletionRequest(
        model="claude-haiku-5-5",
        system="be precise",
        messages=(
            Message.user("why did it fail?"),
            Message(
                role="assistant",
                content=(ToolUseBlock(id="t1", name="get_span", input={"span_id": "a"}),),
            ),
            Message.tool_results([ToolResultBlock("t1", "status=ERROR", is_error=False)]),
        ),
        tools=(ToolSpec("get_span", "Fetch a span", {"type": "object"}),),
        max_tokens=256,
        temperature=0.0,
        stop_sequences=("STOP",),
    )
    p = build_params(req)
    assert p["model"] == "claude-haiku-5-5"
    assert p["system"] == "be precise"
    assert p["max_tokens"] == 256
    assert p["temperature"] == 0.0
    assert p["stop_sequences"] == ["STOP"]
    assert p["tools"] == [
        {"name": "get_span", "description": "Fetch a span", "input_schema": {"type": "object"}}
    ]
    assert p["messages"][0] == {
        "role": "user",
        "content": [{"type": "text", "text": "why did it fail?"}],
    }
    assert p["messages"][1]["content"][0] == {
        "type": "tool_use",
        "id": "t1",
        "name": "get_span",
        "input": {"span_id": "a"},
    }
    assert p["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": "status=ERROR",
        "is_error": False,
    }


def test_build_params_omits_optional() -> None:
    p = build_params(CompletionRequest(model="m", messages=(Message.user("x"),)))
    assert "system" not in p
    assert "tools" not in p
    assert "temperature" not in p
    assert "stop_sequences" not in p


def test_parse_response() -> None:
    raw = SimpleNamespace(
        model="claude-haiku-5-5-20261001",
        stop_reason="tool_use",
        content=[
            SimpleNamespace(type="text", text="checking"),
            SimpleNamespace(type="tool_use", id="t9", name="get_logs", input={"span_id": "b"}),
            SimpleNamespace(type="thinking", thinking="..."),
        ],
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=30,
            cache_read_input_tokens=50,
            cache_creation_input_tokens=None,
        ),
    )
    r = parse_response(raw)
    assert r.model == "claude-haiku-5-5-20261001"
    assert r.stop_reason == "tool_use"
    assert r.content == (
        TextBlock("checking"),
        ToolUseBlock(id="t9", name="get_logs", input={"span_id": "b"}),
    )
    assert r.usage == Usage(input_tokens=120, output_tokens=30, cache_read_tokens=50)


def test_parse_unknown_stop_reason_maps_to_other() -> None:
    raw = SimpleNamespace(
        model="m",
        stop_reason="refusal",
        content=[],
        usage=SimpleNamespace(input_tokens=1, output_tokens=0),
    )
    assert parse_response(raw).stop_reason == "other"


def test_map_errors() -> None:
    rl = map_error(_status_error(anthropic.RateLimitError, 429, {"retry-after": "4"}))
    assert isinstance(rl, RateLimitError)
    assert rl.retry_after_s == 4.0
    assert isinstance(
        map_error(_status_error(anthropic.InternalServerError, 500, {})), TransientError
    )
    assert isinstance(map_error(_status_error(anthropic.APIStatusError, 529, {})), TransientError)
    assert isinstance(map_error(_status_error(anthropic.APIStatusError, 408, {})), LLMTimeoutError)
    bad_hint = map_error(_status_error(anthropic.RateLimitError, 429, {"retry-after": "soon"}))
    assert isinstance(bad_hint, RateLimitError)
    assert bad_hint.retry_after_s is None
    assert isinstance(
        map_error(_status_error(anthropic.AuthenticationError, 401, {})), PermanentError
    )
    assert isinstance(map_error(_status_error(anthropic.BadRequestError, 400, {})), PermanentError)
    req = httpx.Request("POST", "https://x")
    assert isinstance(map_error(anthropic.APITimeoutError(request=req)), LLMTimeoutError)
    assert isinstance(map_error(anthropic.APIConnectionError(request=req)), TransientError)


def test_provider_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(PermanentError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider()


async def test_provider_calls_sdk_and_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_create(**params: Any) -> Any:
        captured.update(params)
        return SimpleNamespace(
            model="m",
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="ok")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )

    prov = AnthropicProvider(api_key="test-key")
    monkeypatch.setattr(prov._client.messages, "create", fake_create)
    r = await prov.complete(CompletionRequest(model="m", messages=(Message.user("x"),)))
    assert r.content == (TextBlock("ok"),)
    assert captured["model"] == "m"


async def test_provider_maps_sdk_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(**_: Any) -> Any:
        raise _status_error(anthropic.RateLimitError, 429, {})

    prov = AnthropicProvider(api_key="test-key")
    monkeypatch.setattr(prov._client.messages, "create", boom)
    with pytest.raises(RateLimitError):
        await prov.complete(CompletionRequest(model="m", messages=(Message.user("x"),)))


@pytest.mark.parametrize("hint", ["nan", "inf", "-5", "Wed, 21 Oct 2026 07:28:00 GMT"])
def test_unusable_retry_after_ignored(hint: str) -> None:
    err = map_error(_status_error(anthropic.RateLimitError, 429, {"retry-after": hint}))
    assert isinstance(err, RateLimitError)
    assert err.retry_after_s is None


async def test_provider_aclose(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []

    async def fake_close() -> None:
        closed.append(True)

    prov = AnthropicProvider(api_key="test-key")
    monkeypatch.setattr(prov._client, "close", fake_close)
    await prov.aclose()
    assert closed == [True]
