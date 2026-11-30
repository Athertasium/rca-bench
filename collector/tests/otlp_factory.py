"""Builders for OTLP test payloads (protobuf messages and golden fixtures)."""

from __future__ import annotations

from pathlib import Path

from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

FIXTURES = Path(__file__).parent / "fixtures"

TRACE_ID = bytes.fromhex("4bf92f3577b34da6a3ce929d0e0e4736")
ROOT_ID = bytes.fromhex("00f067aa0ba902b7")
CHILD_ID = bytes.fromhex("b7ad6b7169203331")


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def kv(key: str, value: str) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(string_value=value))


def span(
    span_id: bytes = ROOT_ID,
    *,
    trace_id: bytes = TRACE_ID,
    parent: bytes = b"",
    name: str = "retrieve",
    start: int = 1_000,
    end: int = 2_000,
    error: bool = False,
) -> Span:
    s = Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent,
        name=name,
        kind=Span.SPAN_KIND_INTERNAL,
        start_time_unix_nano=start,
        end_time_unix_nano=end,
    )
    if error:
        s.status.CopyFrom(Status(code=Status.STATUS_CODE_ERROR, message="boom"))
    return s


def traces_request(*spans: Span, service: str = "rag-qa") -> ExportTraceServiceRequest:
    return ExportTraceServiceRequest(
        resource_spans=[
            ResourceSpans(
                resource=Resource(attributes=[kv("service.name", service)]),
                scope_spans=[ScopeSpans(spans=list(spans))],
            )
        ]
    )


def log_record(
    body: str = "hello", *, trace_id: bytes = b"", span_id: bytes = b"", severity: int = 9
) -> LogRecord:
    return LogRecord(
        time_unix_nano=1_500,
        severity_number=severity,  # type: ignore[arg-type]
        body=AnyValue(string_value=body),
        trace_id=trace_id,
        span_id=span_id,
    )


def logs_request(*records: LogRecord, service: str = "rag-qa") -> ExportLogsServiceRequest:
    return ExportLogsServiceRequest(
        resource_logs=[
            ResourceLogs(
                resource=Resource(attributes=[kv("service.name", service)]),
                scope_logs=[ScopeLogs(log_records=list(records))],
            )
        ]
    )


def python_sdk_golden() -> ExportTraceServiceRequest:
    """Encode spans exactly as the real OTel Python SDK exporter would."""
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.resources import Resource as SdkResource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import Status as SdkStatus
    from opentelemetry.trace import StatusCode

    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=SdkResource.create(
            {
                "service.name": "tool-agent",
                "service.version": "2.0.1",
                "deployment.id": "deploy-42",
                "deployment.environment.name": "bench",
            }
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("golden")
    with (
        tracer.start_as_current_span("agent.run"),
        tracer.start_as_current_span(
            "execute_tool search",
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "search",
                "gen_ai.tool.call.id": "call_1",
                "code.file.path": "agent/tools.py",
                "code.line.number": 88,
                "code.function.name": "search",
            },
        ) as child,
    ):
        child.record_exception(TimeoutError("search timed out"))
        child.set_status(SdkStatus(StatusCode.ERROR, "timeout"))
    provider.shutdown()
    return encode_spans(exporter.get_finished_spans())
