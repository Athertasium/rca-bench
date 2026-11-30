import dataclasses

import pytest

from rca_llm import (
    Completion,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)


def test_usage_addition_returns_new_object() -> None:
    a = Usage(input_tokens=10, output_tokens=5, cache_read_tokens=1, cache_write_tokens=2)
    b = Usage(input_tokens=3, output_tokens=4)
    total = a + b
    assert total == Usage(
        input_tokens=13, output_tokens=9, cache_read_tokens=1, cache_write_tokens=2
    )
    assert a.input_tokens == 10  # unchanged


def test_usage_total_input_includes_cache() -> None:
    u = Usage(input_tokens=100, output_tokens=0, cache_read_tokens=50, cache_write_tokens=25)
    assert u.total_input_tokens == 175


def test_message_helpers_build_blocks() -> None:
    m = Message.user("hi")
    assert m.role == "user"
    assert m.content == (TextBlock("hi"),)
    r = Message.tool_results([ToolResultBlock(tool_use_id="t1", content="ok")])
    assert r.role == "user"
    assert isinstance(r.content[0], ToolResultBlock)


def test_message_is_frozen() -> None:
    m = Message.user("hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.role = "assistant"  # type: ignore[misc]


def test_completion_text_and_tool_calls() -> None:
    c = Completion(
        provider="fake",
        model="m",
        content=(
            TextBlock("thinking "),
            ToolUseBlock(id="t1", name="get_span", input={"span_id": "abc"}),
            TextBlock("done"),
        ),
        stop_reason="tool_use",
        usage=Usage(input_tokens=1, output_tokens=1),
        cost_usd=0.0,
        latency_s=0.1,
        attempts=1,
    )
    assert c.text == "thinking done"
    assert [t.name for t in c.tool_calls] == ["get_span"]
    assert c.as_message().role == "assistant"
    assert c.as_message().content == c.content


def test_empty_message_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        Message(role="assistant", content=())
