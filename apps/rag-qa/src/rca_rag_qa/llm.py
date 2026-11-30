"""OpenAI-compatible LLM client with OTel GenAI spans (semconv: gen_ai.*).

The SDK's own retries are off: this client retries, so every HTTP attempt is its
own CLIENT span (``chat <model>`` / ``embeddings <model>``) and rate limits or
timeouts are visible in the trace instead of hidden inside the SDK.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import openai
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from rca_rag_qa.config import ConfigError, Settings
from rca_rag_qa.telemetry import code_attributes, tracer

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
MAX_CONTENT_CHARS = 4000  # cap per captured message content (prompts can be large)
_DEFAULT_PORTS = {"http": 80, "https": 443}


@dataclass(frozen=True)
class ChatResult:
    content: str
    response_id: str
    response_model: str
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None


def _messages_json(messages: list[dict[str, str]]) -> tuple[str, bool]:
    """Messages as JSON with each content capped (stays valid JSON); was anything cut?"""
    cut = False
    capped = []
    for message in messages:
        content = message.get("content", "")
        if len(content) > MAX_CONTENT_CHARS:
            content, cut = content[:MAX_CONTENT_CHARS] + "…", True
        capped.append({**message, "content": content})
    return json.dumps(capped, ensure_ascii=False), cut


def _retry_after_s(err: openai.APIStatusError) -> float | None:
    """The server's requested delay, if present and sane (finite, >= 0)."""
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


def _server_attributes(base_url: str) -> dict[str, str | int]:
    url = urlsplit(base_url)
    if url.scheme not in _DEFAULT_PORTS or not url.hostname:
        raise ConfigError(f"LLM base URL {base_url!r} needs an http(s) scheme and a host")
    return {"server.address": url.hostname, "server.port": url.port or _DEFAULT_PORTS[url.scheme]}


class LLMClient:
    def __init__(self, settings: Settings, client: openai.OpenAI | None = None) -> None:
        self.settings = settings
        self._server = _server_attributes(settings.llm_base_url)
        self._client = client or openai.OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_s,
            max_retries=0,
        )

    def close(self) -> None:
        self._client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self.settings.embed_model
        expected_dim = self.settings.embed_dim

        def call(span: Span) -> list[list[float]]:
            res = self._client.embeddings.create(
                model=model,
                input=texts,
                dimensions=expected_dim,
                encoding_format="float",
            )
            span.set_attribute("gen_ai.response.model", res.model)
            if res.usage is not None:
                span.set_attribute("gen_ai.usage.input_tokens", res.usage.prompt_tokens)
            vectors = [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
            if len(vectors) != len(texts):
                raise ValueError(f"expected {len(texts)} embeddings, got {len(vectors)}")
            dims = {len(v) for v in vectors}
            span.set_attribute("gen_ai.embeddings.dimension.count", min(dims))
            if dims != {expected_dim}:
                raise ValueError(f"expected {expected_dim}-dim embeddings, got {sorted(dims)}")
            return vectors

        attrs = {"rag.embeddings.input_count": len(texts)}
        return self._attempts("embeddings", model, call, attrs, self.embed)

    def chat(self, messages: list[dict[str, str]]) -> ChatResult:
        model = self.settings.chat_model

        def call(span: Span) -> ChatResult:
            if self.settings.capture_content:
                payload, cut = _messages_json(messages)
                span.set_attribute("gen_ai.input.messages", payload)
                span.set_attribute("rag.content_truncated", cut)
            res = self._client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.settings.temperature,
                max_completion_tokens=self.settings.max_tokens,
            )
            choice = res.choices[0]
            result = ChatResult(
                content=choice.message.content or "",
                response_id=res.id,
                response_model=res.model,
                finish_reason=choice.finish_reason,
                input_tokens=res.usage.prompt_tokens if res.usage else None,
                output_tokens=res.usage.completion_tokens if res.usage else None,
            )
            _record_chat(span, result, self.settings.capture_content)
            return result

        attrs = {
            "gen_ai.request.temperature": self.settings.temperature,
            "gen_ai.request.max_tokens": self.settings.max_tokens,
        }
        return self._attempts("chat", model, call, attrs, self.chat)

    def _attempts[T](
        self,
        operation: str,
        model: str,
        call: Callable[[Span], T],
        extra: dict[str, Any],
        caller: Callable[..., Any],
    ) -> T:
        """Run ``call`` with retries; one CLIENT span per attempt."""
        attempts = self.settings.llm_max_retries + 1
        for attempt in range(1, attempts + 1):
            attributes = {
                "gen_ai.operation.name": operation,
                "gen_ai.provider.name": self.settings.llm_provider,
                "gen_ai.request.model": model,
                "rag.llm.attempt": attempt,
                **self._server,
                **code_attributes(caller),
                **extra,
            }
            with tracer.start_as_current_span(
                f"{operation} {model}",
                kind=SpanKind.CLIENT,
                attributes=attributes,
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                try:
                    return call(span)
                except Exception as err:
                    delay = self._on_error(span, err, attempt, attempts)
                    if delay is None:
                        raise
                    # logged inside the span, so the log correlates to the failed attempt
                    log.warning(
                        "%s %s attempt %d/%d failed (%s); retrying in %.2fs",
                        operation,
                        model,
                        attempt,
                        attempts,
                        type(err).__name__,
                        delay,
                    )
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
            span.set_attribute("error.type", type(err).__qualname__)
        will_retry = retryable and attempt < attempts
        span.record_exception(err, escaped=not will_retry)
        span.set_status(Status(StatusCode.ERROR, str(err)[:500]))
        span.set_attribute("rag.llm.will_retry", will_retry)
        if not will_retry:
            return None
        backoff = retry_after if retry_after is not None else 0.5 * 2 ** (attempt - 1)
        delay = max(0.0, min(backoff, self.settings.llm_max_backoff_s))
        span.set_attribute("rag.llm.retry_delay_s", delay)
        return delay


def _record_chat(span: Span, result: ChatResult, capture: bool) -> None:
    span.set_attribute("gen_ai.response.id", result.response_id)
    span.set_attribute("gen_ai.response.model", result.response_model)
    if result.finish_reason:
        span.set_attribute("gen_ai.response.finish_reasons", [result.finish_reason])
    if result.input_tokens is not None:
        span.set_attribute("gen_ai.usage.input_tokens", result.input_tokens)
    if result.output_tokens is not None:
        span.set_attribute("gen_ai.usage.output_tokens", result.output_tokens)
    if capture:
        output, _ = _messages_json([{"role": "assistant", "content": result.content}])
        span.set_attribute("gen_ai.output.messages", output)
