"""Anthropic Messages API adapter."""

from __future__ import annotations

import math
import os
from typing import Any

import anthropic

from rca_llm.errors import (
    LLMError,
    LLMTimeoutError,
    PermanentError,
    RateLimitError,
    TransientError,
)
from rca_llm.providers.base import ProviderResponse
from rca_llm.types import (
    CompletionRequest,
    ContentBlock,
    Message,
    StopReason,
    TextBlock,
    ToolUseBlock,
    Usage,
)

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop_sequence",
}


def _block_to_param(block: ContentBlock) -> dict[str, Any]:
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ToolUseBlock):
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input)}
    return {
        "type": "tool_result",
        "tool_use_id": block.tool_use_id,
        "content": block.content,
        "is_error": block.is_error,
    }


def _message_to_param(msg: Message) -> dict[str, Any]:
    return {"role": msg.role, "content": [_block_to_param(b) for b in msg.content]}


def build_params(req: CompletionRequest) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": req.model,
        "max_tokens": req.max_tokens,
        "messages": [_message_to_param(m) for m in req.messages],
    }
    if req.system:
        params["system"] = req.system
    if req.tools:
        params["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": dict(t.input_schema)}
            for t in req.tools
        ]
    if req.temperature is not None:
        params["temperature"] = req.temperature
    if req.stop_sequences:
        params["stop_sequences"] = list(req.stop_sequences)
    return params


def _parse_block(raw: Any) -> ContentBlock | None:
    if raw.type == "text":
        return TextBlock(raw.text)
    if raw.type == "tool_use":
        return ToolUseBlock(id=raw.id, name=raw.name, input=dict(raw.input))
    return None  # thinking / server-tool blocks are not surfaced


def parse_response(raw: Any) -> ProviderResponse:
    blocks = tuple(b for b in (_parse_block(r) for r in raw.content) if b is not None)
    u = raw.usage
    usage = Usage(
        input_tokens=u.input_tokens or 0,
        output_tokens=u.output_tokens or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", None) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", None) or 0,
    )
    return ProviderResponse(
        model=raw.model,
        content=blocks,
        stop_reason=_STOP_REASONS.get(raw.stop_reason or "", "other"),
        usage=usage,
    )


def _retry_after(err: anthropic.APIStatusError) -> float | None:
    value = err.response.headers.get("retry-after")
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None  # HTTP-date form is not supported; fall back to backoff
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def map_error(err: anthropic.APIError) -> LLMError:
    if isinstance(err, anthropic.APITimeoutError):
        return LLMTimeoutError(str(err))
    if isinstance(err, anthropic.APIConnectionError):
        return TransientError(str(err))
    if isinstance(err, anthropic.APIStatusError):
        if err.status_code == 429:
            return RateLimitError(str(err), retry_after_s=_retry_after(err))
        if err.status_code == 408:
            return LLMTimeoutError(str(err), retry_after_s=_retry_after(err))
        if err.status_code >= 500:
            return TransientError(str(err), retry_after_s=_retry_after(err))
        return PermanentError(f"HTTP {err.status_code}: {err}")
    return PermanentError(str(err))


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise PermanentError("ANTHROPIC_API_KEY is not set")
        # Retries and timeouts are owned by LLMClient, so the SDK must not retry.
        self._client = anthropic.AsyncAnthropic(api_key=key, max_retries=0)

    async def complete(self, request: CompletionRequest) -> ProviderResponse:
        try:
            raw = await self._client.messages.create(**build_params(request))
        except anthropic.APIError as err:
            raise map_error(err) from err
        return parse_response(raw)

    async def aclose(self) -> None:
        await self._client.close()
