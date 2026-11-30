"""The official openai SDK against a real mock-llm server (uvicorn on localhost)."""

import json
import socket
import threading
import time
from collections.abc import Iterator

import httpx
import openai
import pytest
import uvicorn

from rca_mock_llm.api import create_app
from rca_mock_llm.config import Fault, Malformed, MockConfig
from rca_mock_llm.engine import MockEngine


@pytest.fixture
def server(config: MockConfig) -> Iterator[tuple[str, MockEngine]]:
    engine = MockEngine(config)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(
        uvicorn.Config(create_app(engine), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not srv.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/v1", engine
    finally:
        srv.should_exit = True
        thread.join(timeout=10)


def _client(base_url: str, **kw: object) -> openai.OpenAI:
    return openai.OpenAI(base_url=base_url, api_key="mock-key", **kw)  # type: ignore[arg-type]


def test_chat_with_tools_round_trip(server: tuple[str, MockEngine]) -> None:
    client = _client(server[0])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    messages: list[dict[str, object]] = [{"role": "user", "content": "Weather in Paris?"}]
    first = client.chat.completions.create(model="mock-model", messages=messages, tools=tools)  # type: ignore[arg-type]
    call = first.choices[0].message.tool_calls[0]  # type: ignore[index]
    assert call.function.name == "get_weather"  # type: ignore[union-attr]
    assert json.loads(call.function.arguments) == {"city": "Paris"}  # type: ignore[union-attr]
    messages += [
        first.choices[0].message.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": call.id, "content": '{"temp_c": 21}'},
    ]
    second = client.chat.completions.create(model="mock-model", messages=messages, tools=tools)  # type: ignore[arg-type]
    assert second.choices[0].message.content == "It is 21 degrees C in Paris."
    assert second.usage is not None and second.usage.total_tokens > 0


def test_embeddings_default_encoding(server: tuple[str, MockEngine]) -> None:
    client = _client(server[0])
    res = client.embeddings.create(model="mock-embed", input=["capital of france", "bananas"])
    assert len(res.data) == 2 and len(res.data[0].embedding) == 256
    res8 = client.embeddings.create(model="mock-embed", input="x", dimensions=8)
    assert len(res8.data[0].embedding) == 8


def test_sdk_retries_through_rate_limit(server: tuple[str, MockEngine]) -> None:
    base_url, engine = server
    engine.replace_faults(
        (Fault(id="rl", endpoint="chat", times=2, status=429, retry_after_s=0.05),)
    )
    client = _client(base_url, max_retries=3)
    res = client.chat.completions.create(
        model="mock-model", messages=[{"role": "user", "content": "capital of France?"}]
    )
    assert "Paris" in (res.choices[0].message.content or "")
    assert [c.status for c in engine.calls()] == [429, 429, 200]


def test_sdk_error_types(server: tuple[str, MockEngine]) -> None:
    base_url, engine = server
    client = _client(base_url, max_retries=0)
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(openai.NotFoundError):
        client.chat.completions.create(model="gpt-typo", messages=msgs)  # type: ignore[arg-type]
    engine.replace_faults((Fault(id="rl", endpoint="chat", status=429),))
    with pytest.raises(openai.RateLimitError):
        client.chat.completions.create(model="mock-model", messages=msgs)  # type: ignore[arg-type]
    engine.replace_faults((Fault(id="slow", endpoint="chat", delay_ms=1500),))
    with pytest.raises(openai.APITimeoutError):
        _client(base_url, max_retries=0, timeout=0.3).chat.completions.create(
            model="mock-model",
            messages=msgs,  # type: ignore[arg-type]
        )
    engine.replace_faults((Fault(id="bad", malformed=Malformed.INVALID_BODY),))
    with pytest.raises((openai.APIError, json.JSONDecodeError)):
        client.chat.completions.create(model="mock-model", messages=msgs)  # type: ignore[arg-type]


def test_stub_over_http(server: tuple[str, MockEngine]) -> None:
    root = server[0].removesuffix("/v1")
    assert httpx.get(f"{root}/stub/weather").json()["temp_c"] == 21


def test_should_retry_false_stops_sdk_retries(server: tuple[str, MockEngine]) -> None:
    base_url, engine = server
    engine.replace_faults((Fault(id="q", endpoint="chat", status=429, should_retry=False),))
    with pytest.raises(openai.RateLimitError):
        _client(base_url, max_retries=3).chat.completions.create(
            model="mock-model",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert engine.fault_stats()["q"].fired == 1  # one call, no SDK retries
