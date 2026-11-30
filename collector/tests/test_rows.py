"""OTLP protobuf -> DB row conversion (pure, no database)."""

import math

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import (
    AnyValue,
    ArrayValue,
    KeyValue,
    KeyValueList,
)
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from rca_collector.otlp.codec import JSON, decode
from rca_collector.worker.rows import (
    BadPayloadError,
    any_value,
    logs_from_request,
    rows_from_entry,
    spans_from_request,
)

from .otlp_factory import (
    CHILD_ID,
    ROOT_ID,
    TRACE_ID,
    fixture,
    log_record,
    logs_request,
    python_sdk_golden,
    span,
    traces_request,
)


def _av(**kw: object) -> AnyValue:
    return AnyValue(**kw)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_av(string_value="x"), "x"),
        (_av(bool_value=True), True),
        (_av(int_value=-7), -7),
        (_av(double_value=1.5), 1.5),
        (_av(bytes_value=b"\x00\xff"), "AP8="),
        (AnyValue(), None),
        (_av(array_value=ArrayValue(values=[_av(int_value=1), _av(string_value="a")])), [1, "a"]),
        (
            _av(kvlist_value=KeyValueList(values=[KeyValue(key="k", value=_av(bool_value=False))])),
            {"k": False},
        ),
    ],
)
def test_any_value(value: AnyValue, expected: object) -> None:
    assert any_value(value) == expected


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_doubles_become_strings(bad: float) -> None:
    # Postgres JSONB cannot store NaN/Infinity.
    assert any_value(_av(double_value=bad)) == str(bad)


def test_nul_characters_replaced() -> None:
    # Postgres TEXT/JSONB reject U+0000.
    assert any_value(_av(string_value="a\x00b")) == "a�b"
    req = traces_request(span(name="bad\x00name"))
    spans, _ = spans_from_request(req)
    assert spans[0].name == "bad�name"


def test_span_rows_from_js_fixture() -> None:
    req = decode(fixture("js_traces.json"), JSON, ExportTraceServiceRequest)
    spans, events = spans_from_request(req)
    root, child = spans
    assert root.trace_id == "5b8efff798038103d269b633813fc60c"
    assert root.parent_span_id is None
    assert (root.kind, root.status_code, root.status_message) == (
        "server",
        "error",
        "summarize failed",
    )
    assert child.parent_span_id == root.span_id
    assert child.kind == "client"
    assert child.service_name == "notes-pipeline"
    assert child.resource_attributes["service.version"] == "1.4.2"
    assert (child.scope_name, child.scope_version) == ("notes-pipeline", "1.4.2")
    assert child.attributes["gen_ai.usage.input_tokens"] == 812
    assert child.attributes["code.filepath"] == "src/summarize.ts"
    assert child.links == [
        {
            "trace_id": "0af7651916cd43dd8448eb211c80319c",
            "span_id": "b7ad6b7169203331",
            "attributes": {},
        }
    ]
    [event] = events
    assert (event.span_id, event.event_index, event.name) == (child.span_id, 0, "exception")
    assert event.attributes["exception.type"] == "RateLimitError"


def test_span_rows_from_python_sdk() -> None:
    spans, events = spans_from_request(python_sdk_golden())
    names = {s.name for s in spans}
    assert names == {"agent.run", "execute_tool search"}
    assert all(s.service_name == "tool-agent" for s in spans)
    assert [e.name for e in events] == ["exception"]


def test_defaults_when_resource_lacks_service_name() -> None:
    req = traces_request(span())
    req.resource_spans[0].resource.ClearField("attributes")
    spans, _ = spans_from_request(req)
    assert spans[0].service_name == "unknown_service"
    assert spans[0].status_code == "unset"
    assert spans[0].kind == "internal"


def test_unknown_enum_values_fall_back() -> None:
    s = span()
    s.kind = 42  # type: ignore[assignment]
    spans, _ = spans_from_request(traces_request(s))
    assert spans[0].kind == "unspecified"


def test_timestamps_beyond_bigint_rejected() -> None:
    with pytest.raises(BadPayloadError, match="BIGINT"):
        spans_from_request(traces_request(span(start=2**63, end=2**63)))


def test_log_rows_and_dedup_key() -> None:
    req = logs_request(
        log_record("linked", trace_id=TRACE_ID, span_id=ROOT_ID, severity=17),
        log_record("plain"),
    )
    a, b = logs_from_request(req)
    assert (a.trace_id, a.span_id, a.severity_number) == (TRACE_ID.hex(), ROOT_ID.hex(), 17)
    assert a.body == "linked"
    assert b.trace_id is None
    assert a.service_name == "rag-qa"
    assert len(a.dedup_key) == 64
    assert a.dedup_key != b.dedup_key
    again = logs_from_request(req)
    assert [r.dedup_key for r in again] == [a.dedup_key, b.dedup_key]  # deterministic


def test_log_zero_times_become_null() -> None:
    rec = log_record("x")
    rec.time_unix_nano = 0
    [row] = logs_from_request(logs_request(rec))
    assert row.time_ns is None
    assert row.observed_time_ns is None


def test_rows_from_entry_dispatch_and_errors() -> None:
    req = traces_request(span(), span(CHILD_ID, parent=ROOT_ID, error=True))
    batch = rows_from_entry(b"traces", req.SerializeToString())
    assert len(batch.spans) == 2
    assert batch.trace_ids == (TRACE_ID.hex(),)
    logs = rows_from_entry(b"logs", logs_request(log_record()).SerializeToString())
    assert len(logs.logs) == 1
    with pytest.raises(BadPayloadError, match="kind"):
        rows_from_entry(b"metrics", b"")
    with pytest.raises(BadPayloadError, match="protobuf"):
        rows_from_entry(b"traces", b"\xff\xff\xff")
    bad_id = traces_request(Span(trace_id=b"\x01", span_id=ROOT_ID, name="x"))
    with pytest.raises(BadPayloadError, match="trace_id"):
        rows_from_entry(b"traces", bad_id.SerializeToString())


def test_batch_merge() -> None:
    a = rows_from_entry(b"traces", traces_request(span()).SerializeToString())
    b = rows_from_entry(b"logs", logs_request(log_record()).SerializeToString())
    merged = a.merge(b)
    assert (len(merged.spans), len(merged.logs)) == (1, 1)
    assert (len(a.logs), len(b.spans)) == (0, 0)  # inputs unchanged


def test_identical_log_lines_kept_but_redelivery_idempotent() -> None:
    req = logs_request(log_record("same"), log_record("same"))
    a = logs_from_request(req, source="1-0")
    assert a[0].dedup_key != a[1].dedup_key  # two real lines, two rows
    assert [r.dedup_key for r in logs_from_request(req, source="1-0")] == [r.dedup_key for r in a]
    other = logs_from_request(req, source="2-0")
    assert other[0].dedup_key != a[0].dedup_key  # a different stream entry


def test_service_name_is_capped() -> None:
    req = traces_request(span(), service="s" * 10_000)
    spans, _ = spans_from_request(req)
    assert len(spans[0].service_name) == 256
