import base64
import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rca_mock_llm.api import create_app
from rca_mock_llm.config import ChatReply, ChatRule, Fault, Malformed, Match, MockConfig
from rca_mock_llm.engine import MockEngine
from rca_mock_llm.openai_format import NOT_JSON_PREFIX

WEATHER_TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object"}},
}


def chat(client: TestClient, *messages: dict[str, Any], **extra: Any) -> Any:
    body = {"model": "mock-model", "messages": list(messages), **extra}
    return client.post("/v1/chat/completions", json=body)


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def with_faults(engine: MockEngine, *faults: Fault) -> None:
    engine.replace_faults(faults)


# --- chat replies ----------------------------------------------------------------------


def test_recorded_reply(client: TestClient) -> None:
    r = chat(client, user("What is the CAPITAL of France?"))
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion" and body["model"] == "mock-model"
    choice = body["choices"][0]
    assert choice["message"]["content"] == "Paris is the capital of France [doc-1]."
    assert choice["finish_reason"] == "stop" and "tool_calls" not in choice["message"]
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] > 0
    assert r.headers["x-request-id"] == "req_mock_1"


def test_two_step_tool_conversation(client: TestClient) -> None:
    first = chat(client, user("weather in Paris?"), tools=[WEATHER_TOOL]).json()
    msg = first["choices"][0]["message"]
    assert first["choices"][0]["finish_reason"] == "tool_calls"
    (call,) = msg["tool_calls"]
    assert call["function"] == {"name": "get_weather", "arguments": '{"city":"Paris"}'}
    assert call["id"].startswith("call_")
    second = chat(
        client,
        user("weather in Paris?"),
        msg,
        {"role": "tool", "tool_call_id": call["id"], "content": '{"temp_c": 21}'},
        tools=[WEATHER_TOOL],
    ).json()
    assert second["choices"][0]["message"]["content"] == "It is 21 degrees C in Paris."


def test_tool_rule_needs_the_tool_offered(client: TestClient) -> None:
    body = chat(client, user("weather in Paris?")).json()  # no tools -> falls through
    assert body["choices"][0]["message"]["content"].startswith("[mock-llm] no recorded reply")


def test_system_match_and_content_parts(client: TestClient) -> None:
    body = chat(
        client,
        {"role": "system", "content": [{"type": "text", "text": "Return JSON only."}]},
        user("meeting notes ..."),
    ).json()
    assert json.loads(body["choices"][0]["message"]["content"]) == {
        "actions": ["email Bob", "book room"]
    }


def test_deterministic_across_engines(config: MockConfig) -> None:
    a = TestClient(create_app(MockEngine(config)), headers={"Authorization": "Bearer k"})
    b = TestClient(create_app(MockEngine(config)), headers={"Authorization": "Bearer k"})
    assert [chat(a, user("hi")).json() for _ in range(2)] == [
        chat(b, user("hi")).json() for _ in range(2)
    ]


def test_ids_differ_per_call(client: TestClient) -> None:
    assert chat(client, user("hi")).json()["id"] != chat(client, user("hi")).json()["id"]


# --- request errors --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"messages": [{"role": "user", "content": "x"}]}, "model"),
        ({"model": "mock-model", "messages": []}, "messages"),
        ({"model": "mock-model", "messages": [{"role": "bot", "content": "x"}]}, "messages"),
        ({"model": "mock-model", "messages": [{"role": "user", "content": 5}]}, "messages"),
        ({"model": "mock-model", "messages": [user("x")], "stream": True}, "stream"),
        ({"model": "mock-model", "messages": [user("x")], "tools": [{"type": "x"}]}, "tools"),
        ({"model": "mock-model", "messages": [user("x")], "tools": {}}, "tools"),
    ],
)
def test_bad_chat_requests(client: TestClient, body: dict[str, Any], param: str) -> None:
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert r.json()["error"]["param"] == param


@pytest.mark.parametrize("raw", [b"not json", b"[1]", b"\xff"])
def test_body_must_be_json_object(client: TestClient, raw: bytes) -> None:
    r = client.post("/v1/chat/completions", content=raw)
    assert r.status_code == 400 and "error" in r.json()


def test_missing_or_bad_auth(engine: MockEngine) -> None:
    client = TestClient(create_app(engine))
    for headers in ({}, {"Authorization": "Bearer "}, {"Authorization": "Basic abc"}):
        r = client.post(
            "/v1/chat/completions",
            json={"model": "mock-model", "messages": [user("x")]},
            headers=headers,
        )
        assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"


def test_auth_can_be_disabled(engine: MockEngine) -> None:
    client = TestClient(create_app(engine, require_auth=False))
    r = client.post("/v1/chat/completions", json={"model": "mock-model", "messages": [user("x")]})
    assert r.status_code == 200


def test_unknown_model_is_404(client: TestClient, engine: MockEngine) -> None:
    r = client.post("/v1/chat/completions", json={"model": "gpt-typo", "messages": [user("x")]})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"
    assert engine.calls()[-1].status == 404


def test_models_endpoints(client: TestClient) -> None:
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "mock-model-mini" in ids
    assert client.get("/v1/models/mock-embed").json()["id"] == "mock-embed"
    assert client.get("/v1/models/nope").status_code == 404
    assert client.get("/healthz").json() == {"status": "ok"}


# --- faults ----------------------------------------------------------------------------


def test_rate_limit_then_recovers(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="rl", endpoint="chat", times=2, status=429, retry_after_s=1.5))
    statuses = [chat(client, user("hi")) for _ in range(3)]
    assert [r.status_code for r in statuses] == [429, 429, 200]
    first = statuses[0]
    assert first.headers["retry-after"] == "1.5" and first.headers["retry-after-ms"] == "1500"
    assert first.json()["error"]["code"] == "rate_limit_exceeded"
    log = engine.calls()
    assert [(c.fault, c.fault_call, c.status) for c in log] == [
        ("rl", 1, 429),
        ("rl", 2, 429),
        (None, None, 200),
    ]


def test_on_calls_and_match(client: TestClient, engine: MockEngine) -> None:
    with_faults(
        engine,
        Fault(id="boom", endpoint="chat", match=Match(contains="boom"), on_calls=(2,), status=500),
    )
    codes = [chat(client, user(t)).status_code for t in ("boom", "other", "boom", "boom")]
    assert codes == [200, 200, 500, 200]
    body = chat(client, user("boom")).json()
    assert "choices" in body


def test_server_error_message(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="e", status=503, message="overloaded"))
    r = chat(client, user("hi"))
    assert r.status_code == 503
    assert r.json()["error"] == {
        "message": "overloaded",
        "type": "server_error",
        "param": None,
        "code": None,
    }
    assert "retry-after" not in r.headers


def test_first_triggered_fault_wins_but_all_count(client: TestClient, engine: MockEngine) -> None:
    with_faults(
        engine,
        Fault(id="a", endpoint="chat", on_calls=(2,), status=500),
        Fault(id="b", endpoint="chat", status=429),
    )
    chat(client, user("x"))  # a: call 1 (no trigger), b: call 1 -> fires
    chat(client, user("x"))  # a: call 2 -> fires first
    assert [(c.fault, c.fault_call) for c in engine.calls()] == [("b", 1), ("a", 2)]


def test_delay(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="slow", endpoint="chat", delay_ms=200))
    started = time.monotonic()
    r = chat(client, user("What is the capital of France?"))
    assert time.monotonic() - started >= 0.19
    assert r.status_code == 200 and "Paris" in r.json()["choices"][0]["message"]["content"]


def _content(r: Any) -> Any:
    return r.json()["choices"][0]["message"]


@pytest.mark.parametrize(
    ("malformed", "check"),
    [
        (Malformed.TRUNCATE, lambda m: m["content"] == '{"actions": ["email'),
        (Malformed.EMPTY, lambda m: m["content"] == "" and "tool_calls" not in m),
        (Malformed.NOT_JSON, lambda m: m["content"].startswith(NOT_JSON_PREFIX)),
    ],
)
def test_malformed_content(
    client: TestClient, engine: MockEngine, malformed: Malformed, check: Any
) -> None:
    with_faults(engine, Fault(id="m", endpoint="chat", malformed=malformed))
    r = chat(client, {"role": "system", "content": "return JSON"}, user("notes"))
    assert r.status_code == 200 and check(_content(r))


def test_malformed_tool_calls(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="m", endpoint="chat", malformed=Malformed.BAD_TOOL_ARGS))
    r = chat(client, user("weather?"), tools=[WEATHER_TOOL])
    args = _content(r)["tool_calls"][0]["function"]["arguments"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(args)
    with_faults(engine, Fault(id="d", endpoint="chat", malformed=Malformed.DROP_TOOL_CALLS))
    r = chat(client, user("weather?"), tools=[WEATHER_TOOL])
    assert "tool_calls" not in _content(r)
    assert r.json()["choices"][0]["finish_reason"] == "stop"


def test_invalid_body(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="m", malformed=Malformed.INVALID_BODY))
    r = chat(client, user("hi"))
    assert r.status_code == 200
    with pytest.raises(json.JSONDecodeError):
        json.loads(r.content)


# --- embeddings ------------------------------------------------------------------------


def test_embeddings_float_and_base64(client: TestClient) -> None:
    body = {"model": "mock-embed", "input": ["paris france", "bananas"]}
    floats = client.post("/v1/embeddings", json=body).json()
    assert [d["index"] for d in floats["data"]] == [0, 1]
    assert len(floats["data"][0]["embedding"]) == 256
    b64 = client.post("/v1/embeddings", json={**body, "encoding_format": "base64"}).json()
    raw = base64.b64decode(b64["data"][0]["embedding"])
    assert len(raw) == 256 * 4
    assert floats["usage"]["prompt_tokens"] > 0


def test_embeddings_dimensions_and_single_string(client: TestClient) -> None:
    r = client.post("/v1/embeddings", json={"model": "mock-embed", "input": "x", "dimensions": 8})
    assert len(r.json()["data"][0]["embedding"]) == 8


@pytest.mark.parametrize(
    "extra",
    [
        {"input": []},
        {"input": [[1, True]]},
        {"input": [3.5]},
        {"input": "x", "dimensions": 0},
        {"input": "x", "dimensions": True},
        {"input": "x", "encoding_format": "int8"},
    ],
)
def test_bad_embedding_requests(client: TestClient, extra: dict[str, Any]) -> None:
    r = client.post("/v1/embeddings", json={"model": "mock-embed", **extra})
    assert r.status_code == 400


def test_embedding_faults(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="e", endpoint="embeddings", status=429, times=1))
    body = {"model": "mock-embed", "input": "x"}
    assert client.post("/v1/embeddings", json=body).status_code == 429
    assert client.post("/v1/embeddings", json=body).status_code == 200
    assert chat(client, user("x")).status_code == 200  # chat unaffected


# --- stubs + admin ---------------------------------------------------------------------


def test_stubs(client: TestClient, engine: MockEngine) -> None:
    assert client.get("/stub/weather").json() == {"city": "Paris", "temp_c": 21}
    down = client.post("/stub/notes-down", json={"note": "x"})
    assert down.status_code == 503 and down.json() == {"error": "unavailable"}
    assert client.get("/stub/nope").status_code == 404
    with_faults(engine, Fault(id="s", endpoint="stub", match=Match(stub="weather"), status=500))
    assert client.get("/stub/weather").status_code == 500
    assert [c.rule for c in engine.calls()][:3] == ["weather", "notes-down", None]


def test_stub_needs_no_auth(engine: MockEngine) -> None:
    assert TestClient(create_app(engine)).get("/stub/weather").status_code == 200


def test_admin_faults_calls_reset(client: TestClient, engine: MockEngine) -> None:
    put = client.put(
        "/_admin/faults", json=[{"id": "rl", "endpoint": "chat", "status": 429, "times": 1}]
    )
    assert put.json() == {"faults": ["rl"]}
    assert client.get("/_admin/faults").json()["faults"][0]["status"] == 429
    assert chat(client, user("x")).status_code == 429
    calls = client.get("/_admin/calls").json()["calls"]
    assert calls[0]["fault"] == "rl" and calls[0]["seq"] == 1
    assert client.post("/_admin/reset").json() == {"status": "reset"}
    assert client.get("/_admin/calls").json() == {"calls": [], "dropped": 0}
    assert client.put("/_admin/faults", json=[]).json() == {"faults": []}
    assert chat(client, user("x")).status_code == 200


@pytest.mark.parametrize("raw", [b"nope", b'{"id": "x"}', b'[{"id": "x"}]'])
def test_admin_rejects_bad_faults(client: TestClient, raw: bytes) -> None:
    r = client.put("/_admin/faults", content=raw)
    assert r.status_code == 400 and "invalid faults" in r.json()["error"]["message"]


# --- review follow-ups -----------------------------------------------------------------


def test_n_above_one_rejected(client: TestClient) -> None:
    assert chat(client, user("x"), n=2).status_code == 400
    assert chat(client, user("x"), n=1, stream=False).status_code == 200


def test_openai_message_shapes_accepted(client: TestClient) -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    r = chat(
        client,
        {"role": "developer", "content": "be brief"},
        {"role": "user", "content": "weather?", "name": "alice"},
        {"role": "assistant", "content": None, "name": "bot", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "21C"},
        tools=[WEATHER_TOOL],
        max_completion_tokens=50,
        parallel_tool_calls=False,
        tool_choice="auto",
        response_format={"type": "text"},
    )
    assert _content(r)["content"] == "It is 21 degrees C in Paris."


def test_tool_results_reset_on_new_user_turn(client: TestClient) -> None:
    history = [
        user("weather in Paris?"),
        {"role": "assistant", "content": None, "tool_calls": []},
        {"role": "tool", "tool_call_id": "c1", "content": "21C"},
        {"role": "assistant", "content": "It is 21 degrees C in Paris."},
    ]
    r = chat(client, *history, user("and the weather tomorrow?"), tools=[WEATHER_TOOL])
    assert _content(r)["tool_calls"][0]["function"]["name"] == "get_weather"


def test_tool_results_contain_matches_tool_messages_of_current_turn(config: MockConfig) -> None:
    rules = (
        ChatRule(
            id="on-error",
            match=Match(tool_results_contain="tool error:"),
            reply=ChatReply(content="Sorry, the lookup failed."),
        ),
        *config.chat,
    )
    engine = MockEngine(MockConfig(models=config.models, chat=rules))
    client = TestClient(create_app(engine), headers={"Authorization": "Bearer k"})
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    failed = [
        user("weather in Paris?"),
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "Tool error: HTTP 503"},
    ]
    assert _content(chat(client, *failed, tools=[WEATHER_TOOL]))["content"] == (
        "Sorry, the lookup failed."
    )
    ok = [*failed[:2], {"role": "tool", "tool_call_id": "c1", "content": "21C"}]
    assert _content(chat(client, *ok, tools=[WEATHER_TOOL]))["content"] == (
        "It is 21 degrees C in Paris."
    )
    # an error from an earlier user turn does not leak into the new one
    later = [*failed, {"role": "assistant", "content": "Sorry."}, user("weather in Paris?")]
    assert _content(chat(client, *later, tools=[WEATHER_TOOL]))["tool_calls"]


def test_fault_code_and_should_retry(client: TestClient, engine: MockEngine) -> None:
    with_faults(
        engine,
        Fault(id="q", endpoint="chat", status=429, code="insufficient_quota", should_retry=False),
    )
    r = chat(client, user("x"))
    assert r.json()["error"]["code"] == "insufficient_quota"
    assert r.headers["x-should-retry"] == "false"


def test_noop_malformed_reported(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="bta", endpoint="chat", malformed=Malformed.BAD_TOOL_ARGS))
    chat(client, user("capital of France?"))  # plain-content reply: nothing to break
    (call,) = engine.calls()
    assert (call.fault, call.fault_applied, call.status) == ("bta", False, 200)
    stats = client.get("/_admin/faults/stats").json()["faults"]["bta"]
    assert stats == {"matched": 1, "fired": 1, "applied": 0}


def test_stats_and_call_filters(client: TestClient, engine: MockEngine) -> None:
    with_faults(engine, Fault(id="rl", endpoint="chat", on_calls=(2,), status=429))
    for _ in range(3):
        chat(client, user("x"))
    stats = client.get("/_admin/faults/stats").json()["faults"]["rl"]
    assert stats == {"matched": 3, "fired": 1, "applied": 1}
    only = client.get("/_admin/calls", params={"fault": "rl"}).json()["calls"]
    assert [c["seq"] for c in only] == [2]
    later = client.get("/_admin/calls", params={"since_seq": 1}).json()["calls"]
    assert [c["seq"] for c in later] == [2, 3]


def test_ids_reproducible_after_reset(client: TestClient) -> None:
    first = [chat(client, user("hi")).json()["id"] for _ in range(2)]
    chat(client, user("something else"))
    client.post("/_admin/reset")
    assert [chat(client, user("hi")).json()["id"] for _ in range(2)] == first
    assert first[0] != first[1]


def test_embeddings_accept_token_arrays(client: TestClient) -> None:
    a = client.post("/v1/embeddings", json={"model": "mock-embed", "input": [[1, 2, 3]]}).json()
    b = client.post("/v1/embeddings", json={"model": "mock-embed", "input": [1, 2, 3]}).json()
    assert a["data"][0]["embedding"] == b["data"][0]["embedding"]


def test_oversized_body_rejected_early(client: TestClient) -> None:
    r = client.post(
        "/v1/chat/completions", content=b"{}", headers={"content-length": str(9 * 1024 * 1024)}
    )
    assert r.status_code == 400
