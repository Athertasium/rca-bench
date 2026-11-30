"""Mock configuration: recorded replies, HTTP stubs and injectable faults (YAML).

A config file has up to four top-level keys; several files are merged in order
(rules and faults concatenated, models unioned, duplicate ids/stubs rejected)::

    models: [mock-model, mock-embed]        # anything else -> 404 model_not_found
    chat:                                    # first matching rule wins
      - id: rag-answer
        match: {contains: "answer using the context", tool_results: 0}
        reply: {content: "Paris [1]"}
      - id: agent-search
        match: {tool: search, last_role: user}
        reply: {tool_calls: [{name: search, arguments: {query: weather}}]}
    stubs:                                   # GET/POST /stub/<name>
      weather: {status: 200, body: {temp_c: 21}}
    faults:                                  # first triggered fault wins
      - id: rate-limit
        endpoint: chat
        times: 2                             # first 2 matching calls only
        status: 429
        retry_after_s: 1
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEFAULT_MODELS = ("mock-model", "mock-embed")


class ConfigError(ValueError):
    pass


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Match(_Frozen):
    """All set fields must hold. Text matches are case-insensitive substrings."""

    model: str | None = None
    contains: str | None = None  # last user message (chat) / any input (embeddings)
    system_contains: str | None = None
    tool: str | None = None  # the request offers a tool with this name
    last_role: Literal["system", "developer", "user", "assistant", "tool"] | None = None
    tool_results: int | None = Field(default=None, ge=0)  # role=tool messages so far
    # substring of any tool message since the last user message (e.g. a tool error)
    tool_results_contain: str | None = None
    stub: str | None = None  # stub name (/stub/<name>)


class ToolCallSpec(_Frozen):
    name: str = Field(min_length=1)
    # dict -> JSON-encoded; str -> sent verbatim (lets a rule send broken arguments)
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class ChatReply(_Frozen):
    content: str | None = None
    tool_calls: tuple[ToolCallSpec, ...] = ()
    finish_reason: str | None = None  # default: "tool_calls" if tool_calls else "stop"

    @model_validator(mode="after")
    def _non_empty(self) -> Self:
        if self.content is None and not self.tool_calls:
            raise ValueError("reply needs content or tool_calls")
        return self


class ChatRule(_Frozen):
    id: str = Field(min_length=1)
    match: Match = Match()
    reply: ChatReply


_NO_BODY = frozenset({204, 205, 304})


class StubReply(_Frozen):
    status: int = Field(default=200, ge=200, le=599)
    body: Any = None

    @model_validator(mode="after")
    def _body_allowed(self) -> Self:
        if self.status in _NO_BODY:
            raise ValueError(f"stub status {self.status} cannot carry a body; use 200")
        return self


class Malformed(StrEnum):
    TRUNCATE = "truncate"  # content cut in half (e.g. JSON missing its closing brace)
    EMPTY = "empty"  # content "" and no tool calls
    NOT_JSON = "not_json"  # chatty prose instead of the expected JSON
    BAD_TOOL_ARGS = "bad_tool_args"  # tool call arguments are not valid JSON
    DROP_TOOL_CALLS = "drop_tool_calls"  # tool calls removed, content kept
    INVALID_BODY = "invalid_body"  # HTTP 200 whose body is not valid JSON


_CHAT_ONLY = frozenset(Malformed) - {Malformed.INVALID_BODY}

Endpoint = Literal["chat", "embeddings", "stub", "any"]


class Fault(_Frozen):
    id: str = Field(min_length=1)
    endpoint: Endpoint = "any"
    match: Match = Match()
    on_calls: tuple[int, ...] | None = None  # 1-based matching-call numbers that trigger
    times: int | None = Field(default=None, ge=1)  # trigger on the first N matching calls
    status: int | None = Field(default=None, ge=400, le=599)
    message: str | None = None
    code: str | None = None  # overrides the OpenAI error code (e.g. insufficient_quota)
    should_retry: bool | None = None  # sends x-should-retry, which the openai SDKs obey
    retry_after_s: float | None = Field(default=None, ge=0, le=3600)
    delay_ms: int = Field(default=0, ge=0, le=600_000)
    malformed: Malformed | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.status is None and self.malformed is None and self.delay_ms == 0:
            raise ValueError(f"fault {self.id!r} does nothing (set status, malformed or delay_ms)")
        if self.status is not None and self.malformed is not None:
            raise ValueError(f"fault {self.id!r}: status and malformed are exclusive")
        if self.malformed in _CHAT_ONLY and self.endpoint != "chat":
            raise ValueError(f"fault {self.id!r}: malformed={self.malformed} needs endpoint chat")
        if self.on_calls is not None and (not self.on_calls or any(n < 1 for n in self.on_calls)):
            raise ValueError(f"fault {self.id!r}: on_calls must be non-empty and 1-based")
        if self.status is None and (self.code or self.should_retry is not None):
            raise ValueError(f"fault {self.id!r}: code/should_retry need a status")
        return self

    def triggers_on(self, call_number: int) -> bool:
        if self.on_calls is not None and call_number not in self.on_calls:
            return False
        return self.times is None or call_number <= self.times


class MockConfig(_Frozen):
    models: tuple[str, ...] = DEFAULT_MODELS
    chat: tuple[ChatRule, ...] = ()
    stubs: dict[str, StubReply] = Field(default_factory=dict)
    faults: tuple[Fault, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        for kind, ids in (("chat rule", [r.id for r in self.chat]), ("fault", _ids(self.faults))):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            if dupes:
                raise ValueError(f"duplicate {kind} id(s): {', '.join(dupes)}")
        return self

    def with_faults(self, faults: Iterable[Fault]) -> MockConfig:
        return MockConfig(
            models=self.models, chat=self.chat, stubs=self.stubs, faults=tuple(faults)
        )


def _ids(faults: Iterable[Fault]) -> list[str]:
    return [f.id for f in faults]


def parse_faults(data: Any) -> tuple[Fault, ...]:
    """Validate a fault list (admin API body)."""
    if not isinstance(data, list):
        raise ConfigError("faults must be a list")
    try:
        faults = tuple(Fault.model_validate(item) for item in data)
        return MockConfig(faults=faults).faults  # duplicate-id check
    except ValidationError as err:
        raise ConfigError(str(err)) from err


def _files(paths: Iterable[Path]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if path.is_dir():
            out.extend(sorted([*path.glob("*.yaml"), *path.glob("*.yml")]))
        elif path.is_file():
            out.append(path)
        else:
            raise ConfigError(f"config path not found: {path}")
    return out


def _section[T: (list[Any], dict[str, Any])](
    file: Path, doc: dict[str, Any], key: str, kind: type[T]
) -> T:
    value = doc.get(key)
    if value is None:
        return kind()
    if not isinstance(value, kind):
        raise ConfigError(f"{file}: {key} must be a {kind.__name__}")
    return value


def load_config(paths: Iterable[Path]) -> MockConfig:
    """Merge YAML files (directories expand to their *.yaml files, sorted)."""
    models: list[str] = list(DEFAULT_MODELS)
    merged: dict[str, Any] = {"chat": [], "stubs": {}, "faults": []}
    for file in _files(paths):
        try:
            doc = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as err:
            raise ConfigError(f"{file}: invalid YAML: {err}") from err
        if not isinstance(doc, dict):
            raise ConfigError(f"{file}: top level must be a mapping")
        unknown = set(doc) - {"models", "chat", "stubs", "faults"}
        if unknown:
            raise ConfigError(f"{file}: unknown key(s) {sorted(unknown)}")
        doc_models = _section(file, doc, "models", list)
        if not all(isinstance(m, str) and m for m in doc_models):
            raise ConfigError(f"{file}: models must be non-empty strings")
        models.extend(m for m in doc_models if m not in models)
        merged["chat"].extend(_section(file, doc, "chat", list))
        merged["faults"].extend(_section(file, doc, "faults", list))
        for name, stub in _section(file, doc, "stubs", dict).items():
            if name in merged["stubs"]:
                raise ConfigError(f"{file}: stub {name!r} defined twice")
            merged["stubs"][name] = stub
    try:
        return MockConfig.model_validate({"models": models, **merged})
    except ValidationError as err:
        raise ConfigError(str(err)) from err
