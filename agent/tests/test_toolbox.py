import json
from pathlib import Path
from typing import Any

import jsonschema
from pydantic import Field

from rca_agent.tools import Tool, ToolBox, ToolError, build_toolbox
from rca_agent.tools.base import MAX_OUTPUT_CHARS, ToolInput, clip, compact_value
from rca_agent.tools.repo import LocalGitRepo
from rca_agent.tools.traces import QueryClient

TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"


class EchoArgs(ToolInput):
    text: str = Field(min_length=1)
    times: int = Field(default=1, ge=1, le=3)


def _box() -> ToolBox:
    def echo(args: EchoArgs) -> dict[str, Any]:
        if args.text == "missing":
            raise ToolError("no such thing")
        if args.text == "crash":
            raise RuntimeError("bug")
        if args.text == "huge":
            return {"data": "x" * (MAX_OUTPUT_CHARS * 2)}
        return {"echo": args.text * args.times}

    return ToolBox([Tool("echo", "Echo text.", EchoArgs, echo)])


def test_execute_success_and_errors() -> None:
    box = _box()
    ok = box.execute("echo", {"text": "hi", "times": 2})
    assert not ok.is_error and json.loads(ok.content) == {"echo": "hihi"}
    unknown = box.execute("nope", {})
    assert unknown.is_error and "available: echo" in unknown.content
    bad = box.execute("echo", {"text": "", "times": 9, "extra": 1})
    assert bad.is_error and bad.content.startswith("invalid arguments for echo:")
    assert all(k in bad.content for k in ("text:", "times:", "extra:"))
    missing = box.execute("echo", {"text": "missing"})
    assert (missing.is_error, missing.content) == (True, "echo failed: no such thing")
    crash = box.execute("echo", {"text": "crash"})
    assert crash.is_error and "failed unexpectedly: RuntimeError: bug" in crash.content


def test_output_is_capped() -> None:
    result = _box().execute("echo", {"text": "huge"})
    assert not result.is_error and len(result.content) < MAX_OUTPUT_CHARS + 200
    assert result.content.endswith("narrow the request, e.g. a smaller range or limit]")


def test_duplicate_tools_are_rejected() -> None:
    tool = Tool("echo", "Echo.", EchoArgs, lambda a: a)
    try:
        ToolBox([tool, tool])
    except ValueError as err:
        assert "duplicate" in str(err)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_clip_and_compact() -> None:
    assert clip("abc", 5) == "abc" and clip("abcdef", 3) == "abc… [3 more chars]"
    value = {"s": "x" * 10, "l": list(range(5)), "n": 1, "d": {"t": "y" * 10}}
    assert compact_value(value, text_limit=4, list_limit=2) == {
        "s": "xxxx… [6 more chars]", "l": [0, 1, "… 3 more items"], "n": 1,
        "d": {"t": "yyyy… [6 more chars]"},
    }  # fmt: skip


def test_the_agent_toolbox(tmp_path: Path) -> None:
    box = build_toolbox(QueryClient("http://127.0.0.1:9"), TRACE, LocalGitRepo(tmp_path))
    assert box.names == [
        "get_trace", "get_span", "search_spans", "get_logs", "deploy_meta",
        "fetch_source", "git_blame", "recent_commits", "show_commit",
    ]  # fmt: skip
    for spec in box.specs():
        jsonschema.Draft202012Validator.check_schema(spec.input_schema)
        assert "$ref" not in json.dumps(spec.input_schema) and len(spec.description) > 20
    unreachable = box.execute("get_trace", {})
    assert unreachable.is_error and "query API unavailable" in unreachable.content
    injected = box.execute("show_commit", {"commit": "--output=/tmp/pwn"})
    assert injected.is_error and injected.content.startswith("invalid arguments")
    escape = box.execute("fetch_source", {"path": "../../etc/passwd"})
    assert escape.is_error and "repo-relative" in escape.content


def test_non_object_arguments_are_an_error_result() -> None:
    class Args(ToolInput):
        x: int = 1

    box = ToolBox([Tool("t", "d", Args, lambda a: {"x": a.x})])
    result = box.execute("t", [1, 2])  # type: ignore[arg-type]
    assert result.is_error and "expected a JSON object" in result.content
