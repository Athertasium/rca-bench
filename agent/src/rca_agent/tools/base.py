"""The agent's tools: input models, execution, error handling, output caps.

A tool never raises into the agent loop. Bad arguments, a missing span, an unreachable
service: each comes back as an error result the model can read and react to. Results are
JSON text capped at MAX_OUTPUT_CHARS; tools compact their own output first (`clip`,
`compact_value`), the cap is the last line of defence.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from rca_agent.schema import tool_input_schema
from rca_llm import ToolSpec

log = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 16_000


class ToolError(Exception):
    """An expected failure, reported to the model as is (not found, bad path, ...)."""


class ToolInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[ToolInput]
    handler: Callable[[Any], Any]

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, tool_input_schema(self.input_model))


def clip(text: str, limit: int) -> str:
    """`text` cut to `limit` characters, saying how much was dropped."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… [{len(text) - limit} more chars]"


def clip_middle(text: str, limit: int) -> str:
    """`text` cut to `limit` characters keeping head and tail (stack traces end in the
    raising frame)."""
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    return f"{text[:head]}… [{len(text) - limit} chars omitted] …{text[-tail:]}"


def compact_value(value: Any, text_limit: int = 300, list_limit: int = 20) -> Any:
    """A JSON value with long strings clipped and long lists shortened."""
    if isinstance(value, str):
        return clip(value, text_limit)
    if isinstance(value, list):
        items = [compact_value(v, text_limit, list_limit) for v in value[:list_limit]]
        if len(value) > list_limit:
            items.append(f"… {len(value) - list_limit} more items")
        return items
    if isinstance(value, dict):
        return {str(k): compact_value(v, text_limit, list_limit) for k, v in value.items()}
    return value


def _validation_problems(err: ValidationError) -> str:
    lines = []
    for e in err.errors(include_url=False):
        loc = ".".join(str(p) for p in e["loc"]) or "arguments"
        lines.append(f"{loc}: {e['msg'].removeprefix('Value error, ')}")
    return "; ".join(lines)


class ToolBox:
    def __init__(self, tools: Sequence[Tool]) -> None:
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate tool names: {names}")
        self._tools = {t.name: t for t in tools}

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(t.spec() for t in self._tools.values())

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"unknown tool {name!r}; available: {', '.join(self._tools)}", True)
        try:
            args = tool.input_model.model_validate(dict(arguments))
        except ValidationError as err:
            return ToolResult(f"invalid arguments for {name}: {_validation_problems(err)}", True)
        except (TypeError, ValueError):
            return ToolResult(f"invalid arguments for {name}: expected a JSON object", True)
        try:
            result = tool.handler(args)
        except ToolError as err:
            return ToolResult(f"{name} failed: {err}", True)
        except Exception as err:  # never let a tool bug kill the investigation
            log.exception("tool %s crashed", name)
            return ToolResult(f"{name} failed unexpectedly: {type(err).__name__}: {err}", True)
        text = json.dumps(result, ensure_ascii=False, default=str, separators=(",", ":"))
        if len(text) > MAX_OUTPUT_CHARS:
            note = "\n[output truncated: narrow the request, e.g. a smaller range or limit]"
            text = text[:MAX_OUTPUT_CHARS] + note
        return ToolResult(text)
