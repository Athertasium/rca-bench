"""OTLP/HTTP receiver: POST /v1/traces and /v1/logs (protobuf or JSON), GET /healthz."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from google.protobuf.message import Message
from google.rpc.status_pb2 import Status as RpcStatus
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from rca_collector.otlp.codec import (
    JSON,
    DecodeError,
    OtlpError,
    PayloadTooLargeError,
    decode,
    decompress,
    encode,
    media_type,
)
from rca_collector.otlp.validate import FilterResult, filter_logs, filter_traces
from rca_collector.queue import IngestQueue, Kind, QueueUnavailableError
from rca_collector.settings import CollectorSettings

log = logging.getLogger(__name__)

# google.rpc.Code values
_INVALID_ARGUMENT = 3
_RESOURCE_EXHAUSTED = 8
_UNAVAILABLE = 14
_RPC_CODES = {413: _RESOURCE_EXHAUSTED, 503: _UNAVAILABLE}
_LOG_LIMIT = 200


def _status_response(
    http: int, message: str, mtype: str, headers: dict[str, str] | None = None
) -> Response:
    code = _RPC_CODES.get(http, _INVALID_ARGUMENT)
    body = encode(RpcStatus(code=code, message=message), mtype)
    return Response(body, status_code=http, media_type=mtype, headers=headers)


def _http_status(err: OtlpError) -> int:
    if isinstance(err, PayloadTooLargeError):
        return 413
    if isinstance(err, DecodeError):
        return 400
    return 415


async def _read_body(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise PayloadTooLargeError(f"body exceeds {limit} bytes")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise PayloadTooLargeError(f"body exceeds {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _traces_response(result: FilterResult[Any]) -> Message:
    resp = ExportTraceServiceResponse()
    if result.rejected:
        resp.partial_success.rejected_spans = result.rejected
        resp.partial_success.error_message = result.error_message
    return resp


def _logs_response(result: FilterResult[Any]) -> Message:
    resp = ExportLogsServiceResponse()
    if result.rejected:
        resp.partial_success.rejected_log_records = result.rejected
        resp.partial_success.error_message = result.error_message
    return resp


_HANDLERS: dict[
    Kind,
    tuple[
        type[Message], Callable[[Any], FilterResult[Any]], Callable[[FilterResult[Any]], Message]
    ],
] = {
    "traces": (ExportTraceServiceRequest, filter_traces, _traces_response),
    "logs": (ExportLogsServiceRequest, filter_logs, _logs_response),
}


@dataclass(frozen=True)
class _Processed:
    result: FilterResult[Any]
    payload: bytes  # serialized validated request; empty when nothing was accepted


def _process(
    kind: Kind, body: bytes, encoding: str | None, mtype: str, max_bytes: int
) -> _Processed:
    """CPU-bound part of an export (inflate, parse, validate, re-serialize).

    Runs in a worker thread so one large request cannot stall the event loop.
    """
    message_cls, filter_fn, _ = _HANDLERS[kind]
    raw = decompress(body, encoding, max_bytes=max_bytes)
    result = filter_fn(decode(raw, mtype, message_cls))
    payload = result.request.SerializeToString() if result.accepted else b""
    return _Processed(result, payload)


async def _export(
    request: Request,
    kind: Kind,
    settings: CollectorSettings,
    queue: IngestQueue,
    decode_slots: asyncio.Semaphore,
) -> Response:
    respond = _HANDLERS[kind][2]
    mtype = JSON
    try:
        mtype = media_type(request.headers.get("content-type"))
        body = await _read_body(request, settings.max_body_bytes)
        async with decode_slots:
            processed = await asyncio.to_thread(
                _process,
                kind,
                body,
                request.headers.get("content-encoding"),
                mtype,
                settings.max_decompressed_bytes,
            )
    except OtlpError as err:
        log.info("rejected %s export: %.*s", kind, _LOG_LIMIT, err)
        return _status_response(_http_status(err), str(err), mtype)
    result = processed.result
    if result.rejected:
        log.info("%s", result.error_message)
    if result.accepted:
        try:
            await queue.publish(kind, processed.payload, result.accepted)
        except QueueUnavailableError as err:
            log.warning("queue unavailable, asking client to retry: %.*s", _LOG_LIMIT, err)
            return _status_response(
                503,
                "ingest queue unavailable",
                mtype,
                headers={"Retry-After": str(settings.retry_after_s)},
            )
    return Response(encode(respond(result), mtype), status_code=200, media_type=mtype)


def create_app(settings: CollectorSettings, queue: IngestQueue) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await queue.aclose()

    app = FastAPI(title="rca-collector", lifespan=lifespan, docs_url=None, redoc_url=None)
    decode_slots = asyncio.Semaphore(settings.max_concurrent_decodes)

    @app.post("/v1/traces")
    async def export_traces(request: Request) -> Response:
        return await _export(request, "traces", settings, queue, decode_slots)

    @app.post("/v1/logs")
    async def export_logs(request: Request) -> Response:
        return await _export(request, "logs", settings, queue, decode_slots)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        ok = await queue.ping()
        return JSONResponse({"status": "ok" if ok else "queue unavailable"}, 200 if ok else 503)

    return app
