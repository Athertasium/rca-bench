"""OpenRouter and NVIDIA adapters (OpenAI-compatible chat completions with tool calling).

Reasoning text is not surfaced nor sent back (reasoning tokens count as output tokens).
OpenRouter can answer HTTP 200 with an `error` body: mapped like the HTTP error.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import openai

from rca_llm.errors import (
    LLMError,
    LLMTimeoutError,
    PermanentError,
    RateLimitError,
    RouteUnavailableError,
    TransientError,
)
from rca_llm.providers.base import ProviderResponse
from rca_llm.types import (
    CompletionRequest,
    ContentBlock,
    Message,
    StopReason,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

BASE_URL = "https://openrouter.ai/api/v1"
KEY_NAMES = ("OPENROUTER_API_KEY", "OPENROUTER_KEY")
NVIDIA_URL = "https://integrate.api.nvidia.com/v1"
_REFUSED = (401, 402, 403, 404)  # key, credit or model: retrying here cannot help
INVALID_ARGUMENTS = "_invalid_arguments"  # tool input when the model wrote broken JSON


@dataclass(frozen=True)
class CompatRoute:
    """One model behind one key (keys are never shared between models)."""

    key_name: str
    model: str
    base_url: str
    model_prefix: str  # keeps prices apart from the same model elsewhere
    extra_body: Mapping[str, Any] = field(default_factory=dict)


ROUTES: Mapping[str, CompatRoute] = {
    "nvidia-nemotron": CompatRoute(
        "NVIDIA_NEMOTRON_API_KEY",
        "nvidia/nemotron-3-ultra-550b-a55b",
        NVIDIA_URL,
        "nvidia-api/",
        {"chat_template_kwargs": {"enable_thinking": True}},
    ),
    "nvidia-kimi": CompatRoute(
        "NVIDIA_KIMI_API_KEY",
        "moonshotai/kimi-k3.1-pro",
        NVIDIA_URL,
        "nvidia-api/",
        {"reasoning_effort": "low"},
    ),
}
_STOP_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
}


def _assistant_param(msg: Message) -> dict[str, Any]:
    text = "".join(b.text for b in msg.content if isinstance(b, TextBlock))
    calls = [
        {
            "id": b.id,
            "type": "function",
            "function": {"name": b.name, "arguments": json.dumps(dict(b.input))},
        }
        for b in msg.content
        if isinstance(b, ToolUseBlock)
    ]
    param: dict[str, Any] = {"role": "assistant", "content": text or None}
    return {**param, "tool_calls": calls} if calls else param


def _user_params(msg: Message) -> Iterator[dict[str, Any]]:
    """Tool results first (they must follow the calls), then the turn's text."""
    for block in msg.content:
        if isinstance(block, ToolResultBlock):
            content = f"ERROR: {block.content}" if block.is_error else block.content
            yield {"role": "tool", "tool_call_id": block.tool_use_id, "content": content}
    text = "\n\n".join(b.text for b in msg.content if isinstance(b, TextBlock))
    if text:
        yield {"role": "user", "content": text}


def build_params(req: CompletionRequest) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    for msg in req.messages:
        messages.extend([_assistant_param(msg)] if msg.role == "assistant" else _user_params(msg))
    params: dict[str, Any] = {
        "model": req.model,
        "max_tokens": req.max_tokens,
        "messages": messages,
    }
    if req.tools:
        params["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": dict(t.input_schema),
                },
            }
            for t in req.tools
        ]
    if req.temperature is not None:
        params["temperature"] = req.temperature
    if req.stop_sequences:
        params["stop"] = list(req.stop_sequences)
    return params


def _arguments(raw: str | None) -> dict[str, Any]:
    try:
        data = json.loads(raw or "{}")
    except ValueError:
        return {INVALID_ARGUMENTS: raw}
    return data if isinstance(data, dict) else {INVALID_ARGUMENTS: raw}


def _usage(raw: Any) -> Usage:
    if raw is None:
        return Usage()
    cached = getattr(getattr(raw, "prompt_tokens_details", None), "cached_tokens", None) or 0
    prompt = raw.prompt_tokens or 0
    cached = min(cached, prompt)
    return Usage(
        input_tokens=prompt - cached,
        output_tokens=raw.completion_tokens or 0,
        cache_read_tokens=cached,
    )


def _limited(text: str, retry_after_s: float | None) -> LLMError:
    if "per-day" in text:  # OpenRouter's daily quota: waiting a minute will not help
        return RouteUnavailableError(text)
    return RateLimitError(text, retry_after_s=retry_after_s)


def _body_error(error: Any) -> LLMError:
    code = error.get("code") if isinstance(error, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    text = f"OpenRouter error {code}: {str(message)[:500]}"
    if code == 429:
        return _limited(text, None)
    if code in _REFUSED:
        return RouteUnavailableError(text)
    if isinstance(code, int) and 400 <= code < 500 and code != 408:
        return PermanentError(text)
    return TransientError(text)


def parse_response(raw: Any, requested_model: str) -> ProviderResponse:
    error = getattr(raw, "error", None)
    if error:
        raise _body_error(error)
    if not getattr(raw, "choices", None):
        raise TransientError("OpenRouter answered without choices")
    choice = raw.choices[0]
    choice_error = getattr(choice, "error", None)
    if choice_error or choice.finish_reason == "error":
        raise _body_error(choice_error or "upstream provider error")
    blocks: list[ContentBlock] = []
    if choice.message.content:
        blocks.append(TextBlock(choice.message.content))
    for i, call in enumerate(choice.message.tool_calls or []):
        blocks.append(
            ToolUseBlock(
                id=call.id or f"{getattr(raw, 'id', None) or 'call'}_{i}",
                name=call.function.name,
                input=_arguments(call.function.arguments),
            )
        )
    # "x:free" may be echoed as "x", which would be priced as the paid variant
    model = raw.model or requested_model
    if requested_model.startswith(f"{model}:"):
        model = requested_model
    return ProviderResponse(
        model=model,
        content=tuple(blocks),
        stop_reason=_STOP_REASONS.get(choice.finish_reason or "", "other"),
        usage=_usage(raw.usage),
    )


def _retry_after(err: openai.APIStatusError) -> float | None:
    try:
        seconds = float(err.response.headers.get("retry-after", "nan"))
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def map_error(err: openai.APIError) -> LLMError:
    if isinstance(err, openai.APITimeoutError):
        return LLMTimeoutError(str(err))
    if isinstance(err, openai.APIConnectionError):
        return TransientError(str(err))
    if isinstance(err, openai.APIStatusError):
        if err.status_code == 429:
            return _limited(str(err), _retry_after(err))
        if err.status_code == 408:
            return LLMTimeoutError(str(err), retry_after_s=_retry_after(err))
        if err.status_code >= 500:
            return TransientError(str(err), retry_after_s=_retry_after(err))
        if err.status_code in _REFUSED:
            return RouteUnavailableError(f"HTTP {err.status_code}: {err}")
        return PermanentError(f"HTTP {err.status_code}: {err}")
    return TransientError(str(err))  # e.g. a body that is not a completion


def _key(api_key: str | None, *names: str) -> str:
    env_keys = (os.environ.get(n, "").strip() for n in names)
    key = api_key or next((k for k in env_keys if k), None)
    if not key:
        raise PermanentError(f"{' / '.join(names)} is not set")
    return key


class OpenAICompatProvider:
    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str,
        *,
        model_prefix: str = "",
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = name
        self._model_prefix = model_prefix
        self._extra = {"extra_body": dict(extra_body)} if extra_body else {}
        # Retries and timeouts are owned by LLMClient, so the SDK must not retry.
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=0, organization="", project=""
        )

    @classmethod
    def for_route(cls, route: CompatRoute, api_key: str | None = None) -> OpenAICompatProvider:
        return cls(
            "nvidia",
            _key(api_key, route.key_name),
            route.base_url,
            model_prefix=route.model_prefix,
            extra_body=route.extra_body,
        )

    async def complete(self, request: CompletionRequest) -> ProviderResponse:
        try:
            params = {**build_params(request), **self._extra}
            raw = await self._client.chat.completions.create(**params)
        except openai.APIError as err:
            raise map_error(err) from err
        except json.JSONDecodeError as err:
            raise TransientError(f"{self.name} sent a body that is not JSON") from err
        response = parse_response(raw, request.model)
        return replace(response, model=f"{self._model_prefix}{response.model}")

    async def aclose(self) -> None:
        await self._client.close()


class OpenRouterProvider(OpenAICompatProvider):
    def __init__(self, api_key: str | None = None, base_url: str = BASE_URL) -> None:
        super().__init__("openrouter", _key(api_key, *KEY_NAMES), base_url)
