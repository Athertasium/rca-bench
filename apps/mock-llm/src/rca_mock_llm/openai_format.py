"""Build OpenAI-compatible response and error bodies (deterministic: no clocks, no RNG)."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from rca_mock_llm.config import ChatReply, Malformed, ToolCallSpec
from rca_mock_llm.request_view import RequestView

CREATED = 1_767_225_600  # fixed "created" timestamp (2026-01-01T00:00:00Z)
NOT_JSON_PREFIX = "Sure! Here is what I found:\n\n"

_ERROR_KINDS: dict[int, tuple[str, str | None]] = {
    400: ("invalid_request_error", None),
    401: ("invalid_request_error", "invalid_api_key"),
    403: ("permission_error", None),
    404: ("invalid_request_error", "model_not_found"),
    408: ("timeout_error", None),
    429: ("requests", "rate_limit_exceeded"),
}


def count_tokens(text: str) -> int:
    """~4 characters per token, at least 1 for non-empty text."""
    return math.ceil(len(text) / 4) if text else 0


def short_hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:24]


def error_body(
    status: int, message: str, param: str | None = None, code: str | None = None
) -> dict[str, Any]:
    kind, default_code = _ERROR_KINDS.get(
        status, ("server_error" if status >= 500 else "api_error", None)
    )
    error = {"message": message, "type": kind, "param": param, "code": code or default_code}
    return {"error": error}


def default_reply(view: RequestView) -> ChatReply:
    """Used when no rule matches: deterministic, and visibly a mock."""
    snippet = " ".join(view.last_user.split())[:200]
    return ChatReply(content=f"[mock-llm] no recorded reply for: {snippet}")


def _arguments(spec: ToolCallSpec) -> str:
    if isinstance(spec.arguments, str):
        return spec.arguments
    return json.dumps(spec.arguments, sort_keys=True, separators=(",", ":"))


def _apply_malformed(
    content: str | None, calls: list[dict[str, Any]], malformed: Malformed | None
) -> tuple[str | None, list[dict[str, Any]]]:
    match malformed:
        case Malformed.TRUNCATE:
            return (content[: len(content) // 2] if content else content), calls
        case Malformed.EMPTY:
            return "", []
        case Malformed.NOT_JSON:
            return NOT_JSON_PREFIX + (content or ""), calls
        case Malformed.BAD_TOOL_ARGS:
            broken = [
                {**c, "function": {**c["function"], "arguments": c["function"]["arguments"][:-1]}}
                for c in calls
            ]
            return content, broken
        case Malformed.DROP_TOOL_CALLS:
            return content or "", []
        case _:
            return content, calls


def chat_completion(
    view: RequestView, reply: ChatReply, id_key: str, malformed: Malformed | None = None
) -> tuple[dict[str, Any], bool]:
    """An OpenAI ``chat.completion`` object, and whether ``malformed`` changed anything.

    ``id_key`` (prompt occurrence number) makes ids unique per call yet reproducible.
    """
    base = short_hash(view.model, view.prompt_text, id_key)
    calls: list[dict[str, Any]] = [
        {
            "id": f"call_{short_hash(base, str(i), spec.name)}",
            "type": "function",
            "function": {"name": spec.name, "arguments": _arguments(spec)},
        }
        for i, spec in enumerate(reply.tool_calls)
    ]
    content, mangled = _apply_malformed(reply.content, calls, malformed)
    applied = malformed is not None and (content != reply.content or mangled != calls)
    calls = mangled
    finish = reply.finish_reason or ("tool_calls" if calls else "stop")
    if not calls and finish == "tool_calls":
        finish = "stop"
    message: dict[str, Any] = {"role": "assistant", "content": content, "refusal": None}
    if calls:
        message["tool_calls"] = calls
    completion_text = (content or "") + "".join(c["function"]["arguments"] for c in calls)
    prompt_tokens = count_tokens(view.prompt_text)
    completion_tokens = count_tokens(completion_text)
    body = {
        "id": f"chatcmpl-{base}",
        "object": "chat.completion",
        "created": CREATED,
        "model": view.model,
        "system_fingerprint": "fp_mock",
        "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return body, applied


def embeddings_list(model: str, vectors: list[Any], prompt_tokens: int) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)
        ],
        "model": model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }
