"""Smoke emitter: a small "RAG answer" trace + correlated logs, exported by the real
OpenTelemetry Python SDK over OTLP/HTTP (protobuf) to the RCA-Bench collector.

    python smoke/py_emit.py --endpoint http://127.0.0.1:4318 --run-id <id>

Prints one JSON line on stdout: {trace_id, service, protocol, spans: {name: span_id}}.
Uses the *current* semconv names (code.file.path, gen_ai.provider.name, ...); the JS
emitter uses the legacy ones.
"""

from __future__ import annotations

import argparse
import json
import logging

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.trace import SpanKind, Status, StatusCode

FILE = "smoke/py_emit.py"


class RetrieverEmptyError(RuntimeError):
    """Raised (and recorded as an escaped exception) by the fake retriever."""


def _providers(endpoint: str, service: str, run_id: str) -> tuple[TracerProvider, LoggerProvider]:
    resource = Resource.create(
        {
            "service.name": service,
            "service.version": "2.0.0",
            "deployment.id": f"deploy-{run_id}",
            "deployment.environment.name": "smoke",
            "vcs.ref.head.revision": "fedcba9876543210fedcba9876543210fedcba98",
        }
    )
    # Simple processors export synchronously, so nothing is lost when the script exits.
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
    )
    logger_provider = LoggerProvider(resource=resource)
    logger_provider.add_log_record_processor(
        SimpleLogRecordProcessor(OTLPLogExporter(endpoint=f"{endpoint}/v1/logs"))
    )
    return tracer_provider, logger_provider


def _emit(tracer: trace.Tracer, log: logging.Logger) -> tuple[str, dict[str, str]]:
    spans: dict[str, str] = {}

    def remember(span: trace.Span, name: str) -> None:
        spans[name] = format(span.get_span_context().span_id, "016x")

    with tracer.start_as_current_span(
        "rag.answer",
        kind=SpanKind.SERVER,
        attributes={
            "code.file.path": FILE,
            "code.line.number": 70,
            "code.function.name": "smoke.answer",
        },
    ) as root:
        remember(root, "rag.answer")
        trace_id = format(root.get_span_context().trace_id, "032x")
        log.info("question received", extra={"question.length": 42})

        with tracer.start_as_current_span(
            "embeddings mock-embed",
            kind=SpanKind.CLIENT,
            attributes={
                "gen_ai.operation.name": "embeddings",
                "gen_ai.provider.name": "mock",
                "gen_ai.request.model": "mock-embed",
                "gen_ai.usage.input_tokens": 12,
                "http.response.status_code": 200,
            },
        ) as embed:
            remember(embed, "embeddings mock-embed")

        try:
            with tracer.start_as_current_span(
                "retrieve",
                attributes={
                    "db.system.name": "postgresql",
                    "code.file.path": FILE,
                    "code.line.number": 96,
                    "code.function.name": "smoke.retrieve",
                },
            ) as retrieve:
                remember(retrieve, "retrieve")
                log.error("retriever returned no chunks")
                raise RetrieverEmptyError("0 chunks for query")
        except RetrieverEmptyError:
            pass  # recorded on the span (escaped=true, status ERROR) by the SDK

        with tracer.start_as_current_span(
            "chat mock-model",
            kind=SpanKind.CLIENT,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "mock",
                "gen_ai.request.model": "mock-model",
                "gen_ai.response.model": "mock-model-001",
                "gen_ai.usage.input_tokens": 300,
                "gen_ai.usage.output_tokens": 0,
                "http.response.status_code": 429,
                "error.type": "429",
            },
        ) as chat:
            remember(chat, "chat mock-model")
            chat.set_status(Status(StatusCode.ERROR, "rate limited"))

        root.set_status(Status(StatusCode.ERROR, "no answer"))
    return trace_id, spans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:4318")
    parser.add_argument("--run-id", default="local")
    args = parser.parse_args()

    endpoint = args.endpoint.rstrip("/")
    service = f"smoke-py-protobuf-{args.run_id}"
    tracer_provider, logger_provider = _providers(endpoint, service, args.run_id)

    log = logging.getLogger("rca-smoke-py")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.addHandler(LoggingHandler(level=logging.INFO, logger_provider=logger_provider))

    try:
        trace_id, spans = _emit(tracer_provider.get_tracer("rca-smoke-py", "0.1.0"), log)
    finally:
        tracer_provider.shutdown()
        logger_provider.shutdown()

    out = {"trace_id": trace_id, "service": service, "protocol": "protobuf", "spans": spans}
    print(json.dumps(out))  # the orchestrator reads this line


if __name__ == "__main__":
    main()
