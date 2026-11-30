"""Typed facts from OTel span attributes, resource attributes and events.

Attribute names, in precedence order for each fact:
1. OTel semantic conventions as of opentelemetry-semantic-conventions 0.66b2
   (pinned in uv.lock), e.g. gen_ai.*, code.file.path, http.response.status_code
2. their legacy OTel aliases (gen_ai.system, code.filepath, http.status_code, ...)
3. popular LLM instrumentations that predate / sidestep gen_ai.*:
   OpenInference (Arize/Phoenix: llm.model_name, llm.token_count.*, tool.name,
   openinference.span.kind) and OpenLLMetry/Traceloop (llm.request.type,
   traceloop.span.kind, traceloop.entity.name)
The first *usable* value wins: a present-but-invalid current attribute does not
hide a valid legacy one. All functions are pure.

Text facts are length-capped so they can be indexed safely (a btree row larger
than ~2.7KB fails with SQLSTATE 54000).

Semantics for consumers (e.g. the RCA agent):
- exception_type is not the same as "span failed": check status_code too.
- http_status_code >= 400 does not imply status error (server 4xx stay UNSET).
- error_type (semconv `error.type`: a class name or status string) and
  exception_type are separate; COALESCE them when you need "the error".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SEMCONV_VERSION = "0.66b2"
MAX_SHORT = 256
MAX_MESSAGE = 2_000
MAX_INT = 2**31 - 1  # Postgres INTEGER

Attrs = Mapping[str, Any]
EventLike = tuple[str, Attrs]

# Name tables: earlier names win when they hold a usable value.
_PROVIDER = ("gen_ai.provider.name", "gen_ai.system", "llm.provider", "llm.system")
_REQUEST_MODEL = ("gen_ai.request.model", "llm.model_name", "llm.request.model")
_RESPONSE_MODEL = ("gen_ai.response.model", "llm.response.model")
_INPUT_TOKENS = (
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.prompt_tokens",
    "llm.token_count.prompt",
    "llm.usage.prompt_tokens",
)
_OUTPUT_TOKENS = (
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.completion_tokens",
    "llm.token_count.completion",
    "llm.usage.completion_tokens",
)
_FINISH_REASONS = ("gen_ai.response.finish_reasons", "gen_ai.response.finish_reason")
_TOOL_NAME = ("gen_ai.tool.name", "tool.name")
_TOOL_CALL_ID = ("gen_ai.tool.call.id", "tool_call.id")
_HTTP_STATUS = ("http.response.status_code", "http.status_code")
_CODE_FILE = ("code.file.path", "code.filepath")
_CODE_LINE = ("code.line.number", "code.lineno")
_DB_SYSTEM = ("db.system.name", "db.system")
_DEPLOY_ENV = ("deployment.environment.name", "deployment.environment")
_VCS_REVISION = ("vcs.ref.head.revision", "vcs.repository.ref.revision", "git.commit.sha")
_TOOL_SPAN_PREFIX = "execute_tool "

# Instrumentation span kinds -> gen_ai.operation.name vocabulary (others lower-cased).
_OPENINFERENCE_KINDS = {
    "LLM": "chat",
    "TOOL": "execute_tool",
    "EMBEDDING": "embeddings",
    "AGENT": "invoke_agent",
}
_TRACELOOP_KINDS = {"tool": "execute_tool", "agent": "invoke_agent"}
_TRACELOOP_REQUEST_TYPES = {
    "chat": "chat",
    "completion": "text_completion",
    "embedding": "embeddings",
}


@dataclass(frozen=True)
class SpanFacts:
    gen_ai_operation: str | None = None
    gen_ai_provider: str | None = None
    gen_ai_request_model: str | None = None
    gen_ai_response_model: str | None = None
    gen_ai_input_tokens: int | None = None
    gen_ai_output_tokens: int | None = None
    gen_ai_finish_reasons: tuple[str, ...] | None = None
    gen_ai_tool_name: str | None = None
    gen_ai_tool_call_id: str | None = None
    http_status_code: int | None = None
    error_type: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    code_filepath: str | None = None
    code_lineno: int | None = None
    code_function: str | None = None
    db_system: str | None = None
    service_version: str | None = None
    deployment_id: str | None = None
    deployment_environment: str | None = None
    vcs_revision: str | None = None


# --- coercion ---------------------------------------------------------------


def text(value: Any, limit: int = MAX_SHORT) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value[:limit] or None


def _message(value: Any) -> str | None:
    return text(value, MAX_MESSAGE)


def _int(value: Any, low: int = 0, high: int = MAX_INT) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        value = int(value)
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            return None
    if not isinstance(value, int):
        return None
    return value if low <= value <= high else None


def _http_status(value: Any) -> int | None:
    return _int(value, low=100, high=599)


def _str_list(value: Any) -> tuple[str, ...] | None:
    items = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    cleaned = tuple(t for t in (text(v) for v in items) if t)
    return cleaned or None


def _pick[T](attrs: Attrs, names: Sequence[str], coerce: Callable[[Any], T | None]) -> T | None:
    """First name whose value survives coercion."""
    for name in names:
        if name in attrs:
            value = coerce(attrs[name])
            if value is not None:
                return value
    return None


# --- extraction ---------------------------------------------------------------


def _operation(a: Attrs) -> str | None:
    explicit = text(a.get("gen_ai.operation.name"))
    if explicit:
        return explicit
    oi_kind = text(a.get("openinference.span.kind"))
    if oi_kind:
        return _OPENINFERENCE_KINDS.get(oi_kind.upper(), oi_kind.lower())
    tl_kind = text(a.get("traceloop.span.kind"))
    if tl_kind and tl_kind.lower() in _TRACELOOP_KINDS:
        return _TRACELOOP_KINDS[tl_kind.lower()]
    request_type = text(a.get("llm.request.type"))
    if request_type:
        return _TRACELOOP_REQUEST_TYPES.get(request_type.lower(), request_type.lower())
    return text(tl_kind.lower()) if tl_kind else None


def _tool_name(a: Attrs, operation: str | None, span_name: str) -> str | None:
    explicit = _pick(a, _TOOL_NAME, text)
    if explicit:
        return explicit
    if operation != "execute_tool":
        return None
    traceloop_entity = text(a.get("traceloop.entity.name"))
    if traceloop_entity:
        return traceloop_entity
    if span_name.startswith(_TOOL_SPAN_PREFIX):
        return text(span_name[len(_TOOL_SPAN_PREFIX) :])
    return None


def _is_true(value: object) -> bool:
    """A boolean flag; the Python SDK records `exception.escaped` as the string "True"."""
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def _exception(a: Attrs, events: Sequence[EventLike]) -> tuple[str | None, str | None]:
    """The exception that ended the span: an escaped one, else the last recorded,
    else span-level `exception.*` attributes. Gaps are backfilled from the span."""
    exceptions = [attrs for name, attrs in events if name == "exception"]
    escaped = [e for e in exceptions if _is_true(e.get("exception.escaped"))]
    chosen: Attrs = (escaped or exceptions or [a])[-1]
    exc_type = text(chosen.get("exception.type")) or text(a.get("exception.type"))
    exc_message = _message(chosen.get("exception.message")) or _message(a.get("exception.message"))
    return exc_type, exc_message


def _code_function(a: Attrs) -> str | None:
    current = text(a.get("code.function.name"))  # already fully qualified
    if current:
        return current
    legacy = text(a.get("code.function"))
    namespace = text(a.get("code.namespace"))
    if legacy and namespace:
        return text(f"{namespace}.{legacy}")
    return legacy


def normalize(
    attributes: Attrs, resource_attributes: Attrs, events: Sequence[EventLike], span_name: str
) -> SpanFacts:
    a, r = attributes, resource_attributes
    operation = _operation(a)
    exc_type, exc_message = _exception(a, events)
    return SpanFacts(
        gen_ai_operation=operation,
        gen_ai_provider=_pick(a, _PROVIDER, text),
        gen_ai_request_model=_pick(a, _REQUEST_MODEL, text),
        gen_ai_response_model=_pick(a, _RESPONSE_MODEL, text),
        gen_ai_input_tokens=_pick(a, _INPUT_TOKENS, _int),
        gen_ai_output_tokens=_pick(a, _OUTPUT_TOKENS, _int),
        gen_ai_finish_reasons=_pick(a, _FINISH_REASONS, _str_list),
        gen_ai_tool_name=_tool_name(a, operation, span_name),
        gen_ai_tool_call_id=_pick(a, _TOOL_CALL_ID, text),
        http_status_code=_pick(a, _HTTP_STATUS, _http_status),
        error_type=text(a.get("error.type")),
        exception_type=exc_type,
        exception_message=exc_message,
        code_filepath=_pick(a, _CODE_FILE, _message),
        code_lineno=_pick(a, _CODE_LINE, _int),
        code_function=_code_function(a),
        db_system=_pick(a, _DB_SYSTEM, text),
        service_version=text(r.get("service.version")),
        deployment_id=text(r.get("deployment.id")),
        deployment_environment=_pick(r, _DEPLOY_ENV, text),
        vcs_revision=_pick(r, _VCS_REVISION, text) or _pick(a, _VCS_REVISION, text),
    )
