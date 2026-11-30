"""Chat model (LangChain ``ChatOpenAI``) with OTel GenAI spans, one per attempt.

LangChain's own retries are off: this client retries, so every HTTP attempt is
its own CLIENT span (``chat <model>``) and rate limits or timeouts are visible
in the trace instead of hidden inside the SDK.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

import openai
from langchain_core.messages import AIMessage, BaseMessage, convert_to_openai_messages
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from pydantic import SecretStr

from rca_tool_agent.config import ConfigError, Settings
from rca_tool_agent.telemetry import code_attributes, tracer

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
MAX_CONTENT_CHARS = 4000
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _server_attributes(base_url: str) -> dict[str, str | int]:
    url = urlsplit(base_url)
    if url.scheme not in _DEFAULT_PORTS or not url.hostname:
        raise ConfigError(f"LLM base URL {base_url!r} needs an http(s) scheme and a host")
    return {"server.address": url.hostname, "server.port": url.port or _DEFAULT_PORTS[url.scheme]}


def _retry_after_s(err: openai.APIStatusError) -> float | None:
    headers = err.response.headers
    for name, divisor in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        raw = headers.get(name)
        if not raw:
            continue
        try:
            value = float(raw) / divisor
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0:
            return value
    return None


def error_type(err: BaseException) -> str:
    """The openai SDK class name (LangChain re-raises e.g. APITimeoutError as its own
    OpenAITimeoutError subclass); else the exception's own class name."""
    for cls in type(err).__mro__:
        if cls.__module__.split(".")[0] == "openai":
            return cls.__qualname__
    return type(err).__qualname__


def messages_json(messages: Sequence[BaseMessage]) -> str:
    """OpenAI-shaped messages as JSON, each string content capped (stays valid JSON)."""
    capped = []
    for message in convert_to_openai_messages(list(messages)):
        content = message.get("content")
        if isinstance(content, str) and len(content) > MAX_CONTENT_CHARS:
            message = {**message, "content": content[:MAX_CONTENT_CHARS] + "…"}
        capped.append(message)
    return json.dumps(capped, ensure_ascii=False)


class ChatClient:
    def __init__(
        self,
        settings: Settings,
        tools: Sequence[BaseTool],
        model: Runnable[Any, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.tool_names = [t.name for t in tools]
        self._server = _server_attributes(settings.llm_base_url)
        self._model = model or ChatOpenAI(
            model=settings.chat_model,
            base_url=settings.llm_base_url,
            api_key=SecretStr(settings.llm_api_key),
            temperature=settings.temperature,
            max_completion_tokens=settings.max_tokens,
            timeout=settings.llm_timeout_s,
            max_retries=0,
        ).bind_tools(list(tools))

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        """One model turn, retried on 408/409/429/5xx, timeouts and connection errors."""
        attempts = self.settings.llm_max_retries + 1
        model = self.settings.chat_model
        for attempt in range(1, attempts + 1):
            attributes = {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": self.settings.llm_provider,
                "gen_ai.request.model": model,
                "gen_ai.request.temperature": self.settings.temperature,
                "gen_ai.request.max_tokens": self.settings.max_tokens,
                "tool_agent.llm.attempt": attempt,
                "tool_agent.llm.tools_offered": self.tool_names,
                **self._server,
                **code_attributes(self.invoke),
            }
            with tracer.start_as_current_span(
                f"chat {model}",
                kind=SpanKind.CLIENT,
                attributes=attributes,
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                if self.settings.capture_content:
                    span.set_attribute("gen_ai.input.messages", messages_json(messages))
                try:
                    reply = self._model.invoke(list(messages))
                except Exception as err:
                    delay = self._on_error(span, err, attempt, attempts)
                    if delay is None:
                        raise
                    log.warning(
                        "chat %s attempt %d/%d failed (%s); retrying in %.2fs",
                        model,
                        attempt,
                        attempts,
                        error_type(err),
                        delay,
                    )
                else:
                    if not isinstance(reply, AIMessage):
                        raise TypeError(f"model returned {type(reply).__name__}, not AIMessage")
                    _record_reply(span, reply, self.settings.capture_content)
                    return reply
            time.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _on_error(self, span: Span, err: Exception, attempt: int, attempts: int) -> float | None:
        """Record the failure on the span; return the retry delay, or None to give up."""
        retryable = isinstance(err, openai.APITimeoutError | openai.APIConnectionError)
        retry_after: float | None = None
        if isinstance(err, openai.APIStatusError):
            span.set_attribute("http.response.status_code", err.status_code)
            span.set_attribute("error.type", str(err.status_code))
            retryable = err.status_code in RETRYABLE_STATUS
            retry_after = _retry_after_s(err)
        else:
            span.set_attribute("error.type", error_type(err))
        will_retry = retryable and attempt < attempts
        span.record_exception(err, escaped=not will_retry)
        span.set_status(Status(StatusCode.ERROR, str(err)[:500]))
        span.set_attribute("tool_agent.llm.will_retry", will_retry)
        if not will_retry:
            return None
        if retry_after is not None:
            span.set_attribute("tool_agent.llm.retry_after_s", retry_after)  # as asked, uncapped
        backoff = retry_after if retry_after is not None else 0.5 * 2 ** (attempt - 1)
        delay = max(0.0, min(backoff, self.settings.llm_max_backoff_s))
        span.set_attribute("tool_agent.llm.retry_delay_s", delay)
        return delay


def _record_reply(span: Span, reply: AIMessage, capture: bool) -> None:
    meta = reply.response_metadata or {}
    if meta.get("id"):
        span.set_attribute("gen_ai.response.id", str(meta["id"]))
    if meta.get("model_name"):
        span.set_attribute("gen_ai.response.model", str(meta["model_name"]))
    if meta.get("finish_reason"):
        span.set_attribute("gen_ai.response.finish_reasons", [str(meta["finish_reason"])])
    usage = reply.usage_metadata
    if usage:
        span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
        span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
    span.set_attribute("tool_agent.llm.tool_calls", [c["name"] for c in reply.tool_calls])
    if reply.invalid_tool_calls:
        span.set_attribute(
            "tool_agent.llm.invalid_tool_calls",
            [c.get("name") or "unknown" for c in reply.invalid_tool_calls],
        )
    if capture:
        span.set_attribute("gen_ai.output.messages", messages_json([reply]))
