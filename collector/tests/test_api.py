import gzip
import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from google.rpc.status_pb2 import Status as RpcStatus
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from rca_collector.api import create_app
from rca_collector.queue import InMemoryQueue
from rca_collector.settings import CollectorSettings

from .otlp_factory import (
    CHILD_ID,
    ROOT_ID,
    fixture,
    log_record,
    logs_request,
    python_sdk_golden,
    span,
    traces_request,
)

PB = {"Content-Type": "application/x-protobuf"}
JS = {"Content-Type": "application/json"}


@pytest.fixture
def queue() -> InMemoryQueue:
    return InMemoryQueue()


@pytest.fixture
def client(queue: InMemoryQueue) -> Iterator[TestClient]:
    settings = CollectorSettings(max_body_bytes=4_096, max_decompressed_bytes=16_384)
    with TestClient(create_app(settings, queue)) as c:
        yield c


def test_protobuf_traces_accepted_and_queued(client: TestClient, queue: InMemoryQueue) -> None:
    req = traces_request(span(), span(CHILD_ID, parent=ROOT_ID))
    r = client.post("/v1/traces", content=req.SerializeToString(), headers=PB)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/x-protobuf"
    assert ExportTraceServiceResponse.FromString(r.content) == ExportTraceServiceResponse()
    [item] = queue.items
    assert (item.kind, item.item_count) == ("traces", 2)
    assert ExportTraceServiceRequest.FromString(item.payload) == req


def test_python_sdk_golden(client: TestClient, queue: InMemoryQueue) -> None:
    golden = python_sdk_golden()
    r = client.post("/v1/traces", content=golden.SerializeToString(), headers=PB)
    assert r.status_code == 200
    queued = ExportTraceServiceRequest.FromString(queue.items[0].payload)
    names = {s.name for rs in queued.resource_spans for ss in rs.scope_spans for s in ss.spans}
    assert names == {"agent.run", "execute_tool search"}


def test_js_json_golden(client: TestClient, queue: InMemoryQueue) -> None:
    r = client.post("/v1/traces", content=fixture("js_traces.json"), headers=JS)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert r.json() == {}
    assert queue.items[0].item_count == 2


def test_partial_success_reported(client: TestClient, queue: InMemoryQueue) -> None:
    req = traces_request(span(), span(b"\x00" * 8))
    r = client.post("/v1/traces", content=req.SerializeToString(), headers=PB)
    assert r.status_code == 200
    resp = ExportTraceServiceResponse.FromString(r.content)
    assert resp.partial_success.rejected_spans == 1
    assert resp.partial_success.error_message
    assert queue.items[0].item_count == 1


def test_nothing_valid_nothing_queued(client: TestClient, queue: InMemoryQueue) -> None:
    r = client.post("/v1/traces", content=b"{}", headers=JS)
    assert r.status_code == 200
    assert queue.items == ()


def test_gzip_body(client: TestClient, queue: InMemoryQueue) -> None:
    body = gzip.compress(traces_request(span()).SerializeToString())
    r = client.post("/v1/traces", content=body, headers=PB | {"Content-Encoding": "gzip"})
    assert r.status_code == 200
    assert queue.items[0].item_count == 1


def test_malformed_body_is_400_with_status(client: TestClient) -> None:
    r = client.post("/v1/traces", content=b"\xff\xff\xff", headers=PB)
    assert r.status_code == 400
    assert RpcStatus.FromString(r.content).message
    r = client.post("/v1/traces", content=b"{oops", headers=JS)
    assert r.status_code == 400
    assert "message" in r.json()


def test_unsupported_media_and_encoding(client: TestClient) -> None:
    assert (
        client.post("/v1/traces", content=b"x", headers={"Content-Type": "text/plain"}).status_code
        == 415
    )
    r = client.post("/v1/traces", content=b"x", headers=PB | {"Content-Encoding": "br"})
    assert r.status_code == 415


def test_too_large(client: TestClient) -> None:
    r = client.post("/v1/traces", content=b"\0" * 5_000, headers=PB)
    assert r.status_code == 413
    bomb = gzip.compress(b"\0" * 100_000)
    r = client.post("/v1/traces", content=bomb, headers=PB | {"Content-Encoding": "gzip"})
    assert r.status_code == 413


def test_queue_down_is_503_retryable(client: TestClient, queue: InMemoryQueue) -> None:
    queue.available = False
    r = client.post("/v1/traces", content=traces_request(span()).SerializeToString(), headers=PB)
    assert r.status_code == 503
    assert r.headers["retry-after"] == "5"
    assert client.get("/healthz").status_code == 503


def test_logs_protobuf_and_json(client: TestClient, queue: InMemoryQueue) -> None:
    req = logs_request(log_record("a"), log_record("bad", trace_id=b"\x01"))
    r = client.post("/v1/logs", content=req.SerializeToString(), headers=PB)
    assert r.status_code == 200
    resp = ExportLogsServiceResponse.FromString(r.content)
    assert resp.partial_success.rejected_log_records == 1
    r = client.post("/v1/logs", content=fixture("js_logs.json"), headers=JS)
    assert r.status_code == 200
    assert json.loads(r.content) == {}
    assert [(i.kind, i.item_count) for i in queue.items] == [("logs", 1), ("logs", 2)]
    assert ExportLogsServiceRequest.FromString(queue.items[1].payload).resource_logs


def test_healthz_ok(client: TestClient) -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_wrong_method(client: TestClient) -> None:
    assert client.get("/v1/traces").status_code == 405


def test_odd_json_shape_is_400_not_500(client: TestClient) -> None:
    body = json.dumps(
        {"resourceSpans": [{"scopeSpans": [{"spans": [{"startTimeUnixNano": {"x": 1}}]}]}]}
    ).encode()
    r = client.post("/v1/traces", content=body, headers=JS)
    assert r.status_code == 400
    assert r.json()["code"] == 3


def test_queue_full_is_503(client: TestClient, queue: InMemoryQueue) -> None:
    from rca_collector.queue import QueueFullError

    async def full(*_: object) -> str:
        raise QueueFullError("backlog")

    queue.publish = full  # type: ignore[method-assign,assignment]
    r = client.post("/v1/traces", content=traces_request(span()).SerializeToString(), headers=PB)
    assert r.status_code == 503
    assert RpcStatus.FromString(r.content).code == 14
