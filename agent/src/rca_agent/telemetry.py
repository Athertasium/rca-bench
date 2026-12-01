"""Self-instrumentation: the agent's own run as an OpenTelemetry trace.

    invoke_agent rca-agent           one investigation (INTERNAL); link -> investigated root
    ├── execute_tool get_trace       the overview (step 0)
    ├── chat <model>                 one per model call (CLIENT), gen_ai.* usage + cost
    ├── execute_tool <name>          one per tool run; submit_report says valid / problems
    └── ...

The root span carries the outcome (status, steps, tool calls, `rca.usage.*` token totals,
`rca.total_cost_usd`, duration), so cost and latency per investigation can be read from
the trace store as well as from the result JSON; per-call `gen_ai.usage.*` / `rca.cost_usd`
live on the chat spans only (summing a trace never double counts). Handled tool errors and
rejected reports keep status UNSET (`rca.tool.is_error`); only a run that ends without a
report is an ERROR span.

Telemetry never changes an investigation: every helper here swallows (and logs) its own
exceptions and returns a neutral value. Exported to the collector under its own service
name (`rca-agent`), never mixed with the investigated services. Without an explicit
provider every span is a no-op (the global provider is ignored).
"""

from __future__ import annotations

import copy
import functools
import logging
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, cast

from opentelemetry import trace
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, TraceFlags, Tracer

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

    from rca_agent.context import TraceContext
    from rca_agent.loop import Investigation
    from rca_llm import Completion

log = logging.getLogger(__name__)
SERVICE_NAME = "rca-agent"
AGENT_SPAN = f"invoke_agent {SERVICE_NAME}"
EXPORT_TIMEOUT_S = 5.0


def _version() -> str:
    try:
        return version("rca-agent")
    except PackageNotFoundError:  # pragma: no cover - running from a source tree
        return "0+unknown"


def _never_raises[F: Callable[..., Any]](default: Any) -> Callable[[F], F]:
    """`fn` returning `default` (a fresh copy for lists/dicts) instead of raising."""

    def decorate(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception:  # telemetry must not change the investigation
                log.warning("telemetry: %s failed", fn.__name__, exc_info=True)
                return copy.copy(default)

        return cast(F, wrapper)

    return decorate


def get_tracer(provider: trace.TracerProvider | None = None) -> Tracer:
    """The agent's tracer; no provider = no tracing (the global provider is never used:
    the agent's spans must not land in whatever pipeline a host process configured)."""
    source = provider if provider is not None else trace.NoOpTracerProvider()
    return source.get_tracer("rca_agent", _version())


def setup_tracing(endpoint: str) -> TracerProvider:
    """A provider exporting OTLP/HTTP protobuf to `<endpoint>/v1/traces`; call
    `.shutdown()` when done (flushes). Not installed globally."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": SERVICE_NAME, "service.version": _version()})
    provider = TracerProvider(resource=resource, shutdown_on_exit=False)  # caller shuts down
    exporter = OTLPSpanExporter(
        endpoint=f"{endpoint.rstrip('/')}/v1/traces", timeout=EXPORT_TIMEOUT_S
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


@_never_raises(default=[])
def investigated_link(context: TraceContext) -> list[Link]:
    """A link to the investigated trace's root span (when known), for trace viewers."""
    if not context.root_span_id:
        return []
    target = SpanContext(
        trace_id=int(context.trace_id, 16),
        span_id=int(context.root_span_id, 16),
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return [Link(target, {"rca.link": "investigated_trace"})]


@_never_raises(default={})
def agent_attributes(context: TraceContext, model: str) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": SERVICE_NAME,
        "gen_ai.request.model": model,
        "rca.investigated.trace_id": context.trace_id,
    }
    if context.service:
        attrs["rca.investigated.service"] = context.service
    if context.revision:
        attrs["rca.investigated.revision"] = context.revision
    return attrs


@_never_raises(default=None)
def record_outcome(span: trace.Span, result: Investigation) -> None:
    cost = result.cost
    attrs: dict[str, Any] = {
        "rca.status": result.status,
        "rca.steps": result.steps,
        "rca.tool_calls": len(result.tool_calls),
        "rca.report_attempts": result.report_attempts,
        "rca.duration_s": round(result.duration_s, 3),
        "rca.usage.input_tokens": cost.usage.total_input_tokens,
        "rca.usage.output_tokens": cost.usage.output_tokens,
        "rca.llm.calls": cost.calls,
        "rca.total_cost_usd": round(cost.cost_usd, 6),
    }
    if cost.unpriced_calls:
        attrs["rca.llm.unpriced_calls"] = cost.unpriced_calls
    if result.report is not None:
        attrs["rca.report.category"] = result.report.category.value
        attrs["rca.report.confidence"] = result.report.confidence
    span.set_attributes(attrs)
    if result.status != "reported":
        span.set_attribute("error.type", result.status)
        span.set_status(Status(StatusCode.ERROR, (result.error or result.status)[:200]))


@_never_raises(default={})
def chat_attributes(model: str, step: int, max_tokens: int) -> dict[str, Any]:
    return {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": model,
        "gen_ai.request.max_tokens": max_tokens,
        "rca.step": step,
    }


@_never_raises(default=None)
def record_completion(span: trace.Span, completion: Completion) -> None:
    usage = completion.usage
    attrs: dict[str, Any] = {
        "gen_ai.provider.name": completion.provider,
        "gen_ai.response.model": completion.model,
        "gen_ai.response.finish_reasons": [r for r in (completion.stop_reason,) if r],
        "gen_ai.usage.input_tokens": usage.total_input_tokens,
        "gen_ai.usage.output_tokens": usage.output_tokens,
        "gen_ai.usage.cache_read.input_tokens": usage.cache_read_tokens,
        "gen_ai.usage.cache_creation.input_tokens": usage.cache_write_tokens,
        "rca.llm.attempts": completion.attempts,
        "rca.llm.latency_s": round(completion.latency_s, 3),
        "rca.llm.tool_calls": [c.name for c in completion.tool_calls],
    }
    if completion.cost_usd is not None:
        attrs["rca.cost_usd"] = round(completion.cost_usd, 6)
    span.set_attributes(attrs)


@_never_raises(default={})
def tool_attributes(step: int, name: str, call_id: str) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "rca.step": step,
    }
    if call_id:
        attrs["gen_ai.tool.call.id"] = call_id
    return attrs


@_never_raises(default=None)
def record_tool_result(span: trace.Span, content: str, is_error: bool) -> None:
    """Handled: the error went back to the model, so the span status stays UNSET."""
    attrs: dict[str, Any] = {"rca.tool.result_chars": len(content), "rca.tool.is_error": is_error}
    if is_error:
        attrs["rca.tool.error"] = content[:300]
    span.set_attributes(attrs)


@_never_raises(default=None)
def set_attribute(span: trace.Span, key: str, value: Any) -> None:
    span.set_attribute(key, value)
