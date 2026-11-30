import gzip
import json

import pytest
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from rca_collector.otlp.codec import (
    JSON,
    PROTOBUF,
    DecodeError,
    PayloadTooLargeError,
    UnsupportedEncodingError,
    UnsupportedMediaTypeError,
    decode,
    decompress,
    encode,
    media_type,
)

from .otlp_factory import CHILD_ID, ROOT_ID, TRACE_ID, fixture, span, traces_request


def test_media_type_normalises_parameters() -> None:
    assert media_type("application/json; charset=utf-8") == JSON
    assert media_type("Application/X-Protobuf") == PROTOBUF
    with pytest.raises(UnsupportedMediaTypeError):
        media_type("text/plain")
    with pytest.raises(UnsupportedMediaTypeError):
        media_type(None)


def test_protobuf_round_trip() -> None:
    req = traces_request(span(), span(CHILD_ID, parent=ROOT_ID))
    out = decode(req.SerializeToString(), PROTOBUF, ExportTraceServiceRequest)
    assert out == req


def test_garbage_protobuf_rejected() -> None:
    with pytest.raises(DecodeError):
        decode(b"\xff\xff\xff\xff", PROTOBUF, ExportTraceServiceRequest)


def test_json_hex_ids_and_unknown_fields() -> None:
    req = decode(fixture("js_traces.json"), JSON, ExportTraceServiceRequest)
    spans = req.resource_spans[0].scope_spans[0].spans
    assert spans[0].trace_id == bytes.fromhex("5b8efff798038103d269b633813fc60c")
    assert spans[1].parent_span_id == spans[0].span_id
    assert spans[1].links[0].span_id == bytes.fromhex("b7ad6b7169203331")
    assert spans[1].start_time_unix_nano == 1732960000100000000
    attrs = {a.key: a.value for a in spans[1].attributes}
    assert attrs["http.response.status_code"].int_value == 429  # JSON number accepted
    assert attrs["gen_ai.usage.input_tokens"].int_value == 812  # JSON string accepted


def test_json_logs_hex_ids() -> None:
    req = decode(fixture("js_logs.json"), JSON, ExportLogsServiceRequest)
    rec = req.resource_logs[0].scope_logs[0].log_records
    assert rec[0].span_id == bytes.fromhex("eee19b7ec3c1b173")
    assert rec[1].trace_id == b""


@pytest.mark.parametrize(
    "body",
    [
        b"{not json",
        b"[]",
        json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "zz"}]}]}]}).encode(),
        json.dumps({"resourceSpans": "nope"}).encode(),
    ],
)
def test_bad_json_rejected(body: bytes) -> None:
    with pytest.raises(DecodeError):
        decode(body, JSON, ExportTraceServiceRequest)


def test_json_round_trip_uses_hex_ids() -> None:
    req = traces_request(span())
    text = encode(req, JSON).decode()
    assert TRACE_ID.hex() in text
    assert decode(text.encode(), JSON, ExportTraceServiceRequest) == req


def test_encode_response_both_formats() -> None:
    resp = ExportTraceServiceResponse()
    resp.partial_success.rejected_spans = 2
    assert json.loads(encode(resp, JSON)) == {"partialSuccess": {"rejectedSpans": "2"}}
    assert ExportTraceServiceResponse.FromString(encode(resp, PROTOBUF)) == resp


def test_decompress_identity_and_gzip() -> None:
    assert decompress(b"abc", None, max_bytes=10) == b"abc"
    assert decompress(b"abc", "identity", max_bytes=10) == b"abc"
    assert decompress(gzip.compress(b"hello"), "gzip", max_bytes=10) == b"hello"


def test_decompress_limits_and_errors() -> None:
    bomb = gzip.compress(b"\0" * 1_000_000)
    with pytest.raises(PayloadTooLargeError):
        decompress(bomb, "gzip", max_bytes=1_000)
    with pytest.raises(PayloadTooLargeError):
        decompress(b"x" * 11, None, max_bytes=10)
    with pytest.raises(UnsupportedEncodingError):
        decompress(b"x", "br", max_bytes=10)
    with pytest.raises(DecodeError):
        decompress(b"not gzip", "gzip", max_bytes=10)


def test_deeply_nested_json_is_decode_error() -> None:
    body = b'{"resourceSpans":' + b"[" * 100_000 + b"]" * 100_000 + b"}"
    with pytest.raises(DecodeError):
        decode(body, JSON, ExportTraceServiceRequest)


@pytest.mark.parametrize(
    "span_json",
    [
        {"startTimeUnixNano": {"nested": 1}},
        {"startTimeUnixNano": "1e999"},
        {"droppedAttributesCount": 1.5},  # unknown enum names are tolerated; bad ints are not
        {"attributes": "nope"},
    ],
)
def test_odd_shapes_are_decode_errors(span_json: dict[str, object]) -> None:
    body = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span_json]}]}]}).encode()
    with pytest.raises(DecodeError):
        decode(body, JSON, ExportTraceServiceRequest)


def test_ids_converted_only_at_otlp_paths() -> None:
    body = json.dumps(
        {
            "someVendorExtension": {"traceId": "not-hex-and-ignored"},
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": TRACE_ID.hex(),
                                    "spanId": ROOT_ID.hex(),
                                    "attributes": [
                                        {
                                            "key": "ctx",
                                            "value": {
                                                "kvlistValue": {
                                                    "values": [
                                                        {
                                                            "key": "traceId",
                                                            "value": {"stringValue": "zz-not-hex"},
                                                        }
                                                    ]
                                                }
                                            },
                                        }
                                    ],
                                }
                            ]
                        }
                    ]
                }
            ],
        }
    ).encode()
    req = decode(body, JSON, ExportTraceServiceRequest)
    s = req.resource_spans[0].scope_spans[0].spans[0]
    assert s.trace_id == TRACE_ID
    kv = s.attributes[0].value.kvlist_value.values[0]
    assert (kv.key, kv.value.string_value) == ("traceId", "zz-not-hex")


def test_long_client_strings_are_truncated() -> None:
    with pytest.raises(UnsupportedMediaTypeError) as ei:
        media_type("x/" + "a" * 10_000)
    assert len(str(ei.value)) < 200
