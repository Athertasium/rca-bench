"""Parse OpenAI-style requests into a small view that rules and faults match against."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rca_mock_llm.config import Endpoint, Match

_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})


class BadRequestError(ValueError):
    """The request is not a valid OpenAI-style request (-> HTTP 400)."""

    def __init__(self, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param


@dataclass(frozen=True)
class RequestView:
    endpoint: Endpoint
    model: str = ""
    last_user: str = ""  # chat: last user message; embeddings: all inputs joined
    system: str = ""
    tools: frozenset[str] = frozenset()
    last_role: str | None = None
    tool_results: int = 0  # role=tool messages since the last user message
    tool_text: str = ""  # their contents, newline-joined
    stub: str | None = None
    prompt_text: str = ""  # everything the model "reads", for token counting


def text_of(content: Any) -> str:
    """Message content as text: a string, or the text parts of a content list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, Mapping)]
        return "\n".join(p for p in parts if isinstance(p, str))
    raise BadRequestError("message content must be a string or a list of parts", "messages")


def _model(body: Mapping[str, Any]) -> str:
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise BadRequestError("you must provide a model parameter", "model")
    return model


def _tool_names(body: Mapping[str, Any]) -> frozenset[str]:
    tools = body.get("tools")
    if tools is None:
        return frozenset()
    if not isinstance(tools, list):
        raise BadRequestError("tools must be a list", "tools")
    names: set[str] = set()
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, Mapping) else None
        name = fn.get("name") if isinstance(fn, Mapping) else None
        if not isinstance(name, str) or not name:
            raise BadRequestError("each tool needs function.name", "tools")
        names.add(name)
    return frozenset(names)


def chat_view(body: Mapping[str, Any]) -> RequestView:
    model = _model(body)
    if body.get("stream"):
        raise BadRequestError("mock-llm does not support stream=true", "stream")
    n = body.get("n", 1)
    if n not in (None, 1):
        raise BadRequestError("mock-llm only supports n=1", "n")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequestError("messages must be a non-empty list", "messages")
    last_user, system, texts, tool_results = "", [], [], 0
    tool_texts: list[str] = []
    last_role: str | None = None
    for msg in messages:
        role = msg.get("role") if isinstance(msg, Mapping) else None
        if role not in _ROLES:
            raise BadRequestError(f"invalid message role {role!r}", "messages")
        text = text_of(msg.get("content"))
        texts.append(text)
        if role in ("system", "developer"):
            system.append(text)
        elif role == "user":
            last_user = text
            tool_results = 0  # a new user turn starts a new tool loop
            tool_texts = []
        elif role == "tool":
            tool_results += 1
            tool_texts.append(text)
        last_role = role
    return RequestView(
        endpoint="chat",
        model=model,
        last_user=last_user,
        system="\n".join(system),
        tools=_tool_names(body),
        last_role=last_role,
        tool_results=tool_results,
        tool_text="\n".join(tool_texts),
        prompt_text="\n".join(texts),
    )


def _is_tokens(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(t, int) and not isinstance(t, bool) for t in value)
    )


def embedding_inputs(body: Mapping[str, Any]) -> list[str]:
    """Inputs as text. Token arrays (sent by e.g. LangChain's OpenAIEmbeddings) become
    ``"t<id> t<id> ..."`` so equal token sequences still embed identically."""
    raw = body.get("input")
    inputs = [raw] if isinstance(raw, str) or _is_tokens(raw) else raw
    if not isinstance(inputs, list) or not inputs:
        raise BadRequestError("input must be a non-empty string, token array or list", "input")
    texts: list[str] = []
    for item in inputs:
        if isinstance(item, str):
            texts.append(item)
        elif _is_tokens(item):
            texts.append(" ".join(f"t{t}" for t in item))
        else:
            raise BadRequestError("each input must be a string or a token array", "input")
    return texts


def embeddings_view(body: Mapping[str, Any]) -> RequestView:
    model = _model(body)
    joined = "\n".join(embedding_inputs(body))
    return RequestView(endpoint="embeddings", model=model, last_user=joined, prompt_text=joined)


def stub_view(name: str) -> RequestView:
    return RequestView(endpoint="stub", stub=name)


def _has(needle: str | None, haystack: str) -> bool:
    return needle is None or needle.lower() in haystack.lower()


def matches(match: Match, view: RequestView) -> bool:
    return (
        (match.model is None or match.model == view.model)
        and _has(match.contains, view.last_user)
        and _has(match.system_contains, view.system)
        and (match.tool is None or match.tool in view.tools)
        and (match.last_role is None or match.last_role == view.last_role)
        and (match.tool_results is None or match.tool_results == view.tool_results)
        and _has(match.tool_results_contain, view.tool_text)
        and (match.stub is None or match.stub == view.stub)
    )
