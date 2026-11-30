from rca_collector.otlp.validate import filter_logs, filter_traces

from .otlp_factory import (
    CHILD_ID,
    ROOT_ID,
    TRACE_ID,
    log_record,
    logs_request,
    span,
    traces_request,
)


def test_valid_spans_pass_unchanged() -> None:
    req = traces_request(span(), span(CHILD_ID, parent=ROOT_ID))
    result = filter_traces(req)
    assert result.accepted == 2
    assert result.rejected == 0
    assert result.error_message == ""
    assert result.request == req


def test_invalid_spans_dropped_and_reported() -> None:
    bad = [
        span(b"\x01" * 7),  # short span id
        span(b"\x00" * 8),  # all-zero span id
        span(CHILD_ID, trace_id=b"\x00" * 16),  # zero trace id
        span(CHILD_ID, parent=b"\x01\x02"),  # malformed parent
        span(CHILD_ID, start=5, end=4),  # ends before start
    ]
    req = traces_request(span(), *bad)
    before = req.SerializeToString()
    result = filter_traces(req)
    assert (result.accepted, result.rejected) == (1, 5)
    kept = result.request.resource_spans[0].scope_spans[0].spans
    assert [s.span_id for s in kept] == [ROOT_ID]
    assert "span_id" in result.error_message
    assert req.SerializeToString() == before  # input not mutated


def test_empty_containers_pruned() -> None:
    result = filter_traces(traces_request(span(b"\x00" * 8)))
    assert result.accepted == 0
    assert len(result.request.resource_spans) == 0


def test_logs_validation() -> None:
    req = logs_request(
        log_record("ok"),
        log_record("linked", trace_id=TRACE_ID, span_id=ROOT_ID),
        log_record("bad trace", trace_id=b"\x01"),
        log_record("span without trace", span_id=ROOT_ID),
        log_record("bad severity", severity=99),
    )
    result = filter_logs(req)
    assert (result.accepted, result.rejected) == (2, 3)
    assert result.error_message
