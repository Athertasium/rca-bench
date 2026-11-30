"""OpenTelemetry setup (traces + logs over OTLP/HTTP) and the ``traced`` decorator.

Every app span carries ``code.function.name`` / ``code.file.path`` (repo-relative)
/ ``code.line.number`` so the RCA agent can fetch the source behind a span.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import subprocess
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

SERVICE_NAME = "tool-agent"
REPO_ROOT = (
    Path(__file__).resolve().parents[4]
)  # src/rca_tool_agent -> src -> tool-agent -> apps -> repo

tracer = trace.get_tracer("rca_tool_agent", version("rca-tool-agent"))


def repo_path(filename: str) -> str:
    """A source file as a repo-relative POSIX path (absolute if outside the repo)."""
    path = Path(filename).resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


@functools.cache
def _def_line(fn: Callable[..., Any]) -> int:
    """The ``def`` line (``co_firstlineno`` is the first *decorator* line)."""
    first = fn.__code__.co_firstlineno
    try:
        lines, start = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return first
    for offset, line in enumerate(lines):
        if line.lstrip().startswith(("def ", "async def ")):
            return start + offset
    return first


def code_attributes(fn: Callable[..., Any]) -> dict[str, str | int]:
    """Where ``fn`` is defined (unwraps decorators and bound methods): its ``def`` line."""
    target = inspect.unwrap(getattr(fn, "__func__", fn))
    return {
        "code.function.name": f"{target.__module__}.{target.__qualname__}",
        "code.file.path": repo_path(target.__code__.co_filename),
        "code.line.number": _def_line(target),
    }


def traced[**P, R](
    name: str, kind: SpanKind = SpanKind.INTERNAL
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Run the function in a span with its code location; exceptions are recorded."""

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        attributes = code_attributes(fn)

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with tracer.start_as_current_span(name, kind=kind, attributes=attributes):
                return fn(*args, **kwargs)

        return wrapper

    return decorate


def record_error(span: Span, err: BaseException, error_type: str | None = None) -> None:
    """Mark ``span`` failed by ``err`` (escaped: it propagates out of the span)."""
    span.set_attribute("error.type", error_type or type(err).__qualname__)
    span.record_exception(err, escaped=True)
    span.set_status(Status(StatusCode.ERROR, f"{type(err).__name__}: {err}"[:500]))


@contextmanager
def client_span(name: str, attributes: Mapping[str, Any]) -> Iterator[Span]:
    """A CLIENT span (db / http); ``None`` attributes are dropped, failures recorded.

    Callers that know a better ``error.type`` (SQLSTATE, HTTP status) set it on the
    span before re-raising; it is kept."""
    with tracer.start_as_current_span(
        name,
        kind=SpanKind.CLIENT,
        attributes={k: v for k, v in attributes.items() if v is not None},
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except Exception as err:
            existing = getattr(span, "attributes", None) or {}
            known = existing.get("error.type")
            record_error(span, err, str(known) if known is not None else None)
            raise


def git_revision() -> str | None:
    env = os.environ.get("RCA_GIT_SHA", "").strip()
    if env:
        return env
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - fixed argv, git from PATH
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def build_resource() -> Resource:
    attrs: dict[str, str] = {
        "service.name": SERVICE_NAME,
        "service.version": os.environ.get("TOOL_AGENT_SERVICE_VERSION", "").strip()
        or version("rca-tool-agent"),
        "deployment.environment.name": os.environ.get("DEPLOYMENT_ENVIRONMENT", "dev"),
    }
    deployment_id = os.environ.get("DEPLOYMENT_ID", "").strip()
    if deployment_id:
        attrs["deployment.id"] = deployment_id
    revision = git_revision()
    if revision:
        attrs["vcs.ref.head.revision"] = revision
    return Resource.create(attrs)


@dataclass
class Telemetry:
    tracer_provider: TracerProvider
    logger_provider: LoggerProvider

    def shutdown(self) -> None:
        """Flush and stop exporters (call before the process exits)."""
        self.tracer_provider.shutdown()
        self.logger_provider.shutdown()


def init_telemetry(endpoint: str | None = None) -> Telemetry:
    """Export spans and stdlib logs to ``endpoint`` (default $OTEL_EXPORTER_OTLP_ENDPOINT)."""
    base = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    base = base.rstrip("/")
    resource = build_resource()
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{base}/v1/traces"))
    )
    trace.set_tracer_provider(tracer_provider)
    logger_provider = LoggerProvider(resource=resource)
    logger_provider.add_log_record_processor(
        BatchLogRecordProcessor(OTLPLogExporter(endpoint=f"{base}/v1/logs"))
    )
    app_log = logging.getLogger("rca_tool_agent")
    app_log.setLevel(logging.INFO)
    for old in [h for h in app_log.handlers if isinstance(h, LoggingHandler)]:
        app_log.removeHandler(old)  # idempotent: one OTel handler, the newest provider
    app_log.addHandler(
        LoggingHandler(
            level=logging.INFO, logger_provider=logger_provider, log_code_attributes=True
        )
    )
    return Telemetry(tracer_provider, logger_provider)
