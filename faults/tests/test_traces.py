import copy
import itertools
from typing import Any

import pytest

from rca_faults import traces
from rca_faults.apps import RunResult
from rca_faults.catalog import FaultSpec, parse_catalog
from rca_faults.traces import TraceError, check_baseline, check_fault

FAULT: dict[str, Any] = {
    "id": "x-fault",
    "app": "rag-qa",
    "scenario": "warranty",
    "category": "timeout",
    "title": "t",
    "root_cause": "r",
    "mechanism": {"env": {"X": "1"}},
    "outcome": "wrong_output",
    "culprit": {"span": "GET"},
    "accepted": {"categories": ["timeout"], "culprits": [{"span": "execute_tool x"}]},
    "decoys": [
        {"span": "chat slow", "kind": "slow", "note": "n"},
        {"span": "chat retried", "kind": "handled_error", "note": "n"},
    ],
}


def _fault(**changes: Any) -> FaultSpec:
    data = copy.deepcopy(FAULT) | changes
    return parse_catalog({"version": 1, "faults": [data]}).faults[0]


def _span(name: str, status: str = "unset", secs: float = 0.1) -> dict[str, Any]:
    return {"name": name, "status_code": status, "start_ns": 0, "end_ns": int(secs * 1e9)}


def _tree(*spans: dict[str, Any]) -> dict[str, Any]:
    return {
        "trace": {"root_span_id": "r"},
        "spans": list(spans),
        "truncated": False,
        "omitted_spans": 0,
    }


def _result(exit_code: int = 0, met: bool | None = False) -> RunResult:
    return RunResult(
        "rag-qa", "warranty", exit_code, 1.0, {"trace_id": "t", "expectation_met": met}, ""
    )


GOOD = _tree(
    _span("GET", "error"),
    _span("execute_tool x", "error"),
    _span("chat slow", secs=1.5),
    _span("chat retried", "error"),
    _span("chat retried"),
)


def test_valid_fault_run() -> None:
    assert check_fault(_fault(), _result(), GOOD) == []


def test_outcome_problems() -> None:
    assert check_fault(_fault(), _result(exit_code=1), GOOD) == [
        "expected exit 0 with wrong output, got exit 1"
    ]
    assert check_fault(_fault(), _result(met=True), GOOD) == [
        "expected wrong output, but the scenario expectation was met"
    ]
    failed = _fault(outcome="failed")
    assert check_fault(failed, _result(exit_code=1), GOOD) == []
    assert check_fault(failed, _result(exit_code=0), GOOD) == [
        "expected the run to fail, but it exited 0"
    ]


def test_silence() -> None:
    silent = _fault(silent=True)
    assert check_fault(silent, _result(), GOOD) == [
        "silent fault, but error spans: ['GET', 'execute_tool x']"
    ]
    quiet = _tree(_span("GET"), _span("execute_tool x"), _span("chat slow", secs=2),
                  _span("chat retried", "error"))  # fmt: skip
    assert check_fault(silent, _result(), quiet) == []  # a handled decoy error is allowed
    assert check_fault(_fault(), _result(), quiet) == [
        "not silent, but no error spans besides handled decoys"
    ]


def test_culprit_and_decoy_spans_must_show_up() -> None:
    tree = _tree(_span("GET", "error"), _span("chat slow", secs=0.2), _span("chat retried"))
    assert check_fault(_fault(), _result(), tree) == [
        "culprit span 'execute_tool x' is not in the trace",
        "decoy 'chat slow' is not slow (0.20s)",
        "decoy 'chat retried' has no handled error",
    ]
    assert check_fault(
        _fault(), _result(), _tree(_span("GET", "error"), _span("execute_tool x"))
    ) == [
        "decoy span 'chat slow' is not in the trace",
        "decoy span 'chat retried' is not in the trace",
    ]


def test_check_baseline() -> None:
    assert check_baseline(_result(met=True), _tree(_span("a"))) == []
    problems = check_baseline(_result(exit_code=1, met=False), _tree(_span("a", "error")))
    assert problems == ["exit code 1", "expectation not met: None", "error spans: ['a']"]


def test_fetch_trace_waits_for_a_root_and_a_stable_span_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_root = {**_tree(_span("a")), "trace": {"root_span_id": None}}
    one, two = _tree(_span("a")), _tree(_span("a"), _span("b"))
    answers = iter([None, no_root, one, two, two, two])
    urls: list[str] = []

    def fake_get(url: str) -> Any:
        urls.append(url)
        return next(answers)

    monkeypatch.setattr(traces, "_get", fake_get)
    monkeypatch.setattr(traces, "POLL_S", 0)
    monkeypatch.setattr(traces, "QUIET_POLLS", 3)
    assert traces.fetch_trace("http://q/", "abc") == two
    assert urls[0] == "http://q/api/v1/traces/abc" and len(urls) == 6


def test_fetch_trace_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(traces, "_get", lambda url: None)
    monkeypatch.setattr(traces, "POLL_S", 0.01)
    with pytest.raises(TraceError, match="incomplete after"):
        traces.fetch_trace("http://q", "abc", timeout_s=0.05)


def test_get_maps_http_errors() -> None:
    with pytest.raises(TraceError, match="query API"):
        traces._get("http://127.0.0.1:9/nothing")  # nothing listens on port 9


def test_fetch_trace_after_a_drained_stream_takes_the_first_rooted_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter([None, _tree(_span("a"))])
    monkeypatch.setattr(traces, "_get", lambda url: next(answers))
    monkeypatch.setattr(traces, "POLL_S", 0)
    assert traces.fetch_trace("http://q", "abc", drained=True)["spans"][0]["name"] == "a"


def test_fetch_trace_retries_transient_errors_and_rejects_bad_trees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(traces, "POLL_S", 0)
    calls = iter([traces._TransientError("503"), _tree(_span("a"))])

    def flaky(url: str) -> Any:
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(traces, "_get", flaky)
    assert traces.fetch_trace("http://q", "abc", drained=True)["spans"]
    monkeypatch.setattr(
        traces, "_get", lambda url: {**_tree(), "truncated": True, "omitted_spans": 4}
    )
    with pytest.raises(TraceError, match="4 spans omitted"):
        traces.fetch_trace("http://q", "abc")
    monkeypatch.setattr(traces, "_get", lambda url: {"spans": []})
    with pytest.raises(TraceError, match="unexpected trace response"):
        traces.fetch_trace("http://q", "abc")
    monkeypatch.setattr(
        traces, "_get", lambda url: (_ for _ in ()).throw(traces._TransientError("down"))
    )
    monkeypatch.setattr(traces, "TRACE_TIMEOUT_S", 0.01)
    with pytest.raises(TraceError, match="last error: down"):
        traces.fetch_trace("http://q", "abc", timeout_s=0.01)


class FakeRedis:
    def __init__(self, states: Any) -> None:
        self.states, self.closed = iter(states), False

    def xpending(self, stream: str, group: str) -> dict[str, int]:
        state = next(self.states)
        if isinstance(state, Exception):
            raise state
        self.length = state[0]
        return {"pending": state[1]}

    def xlen(self, stream: str) -> int:
        return int(self.length)

    def close(self) -> None:
        self.closed = True


def test_wait_for_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    import redis

    monkeypatch.setattr(traces, "POLL_S", 0)
    fake = FakeRedis([redis.ResponseError("NOGROUP"), (2, 0), (0, 1), (0, 0)])
    monkeypatch.setattr(redis.Redis, "from_url", lambda url: fake)
    traces.wait_for_drain("redis://x", "s")
    assert fake.closed
    stuck = FakeRedis(itertools.repeat((1, 0)))
    monkeypatch.setattr(redis.Redis, "from_url", lambda url: stuck)
    with pytest.raises(TraceError, match="not drained"):
        traces.wait_for_drain("redis://x", "s", timeout_s=0.01)
    broken = FakeRedis([redis.ConnectionError("down")])
    monkeypatch.setattr(redis.Redis, "from_url", lambda url: broken)
    with pytest.raises(TraceError, match="cannot watch stream"):
        traces.wait_for_drain("redis://x", "s")


def test_a_failed_run_needs_an_error_span() -> None:
    failed = _fault(outcome="failed")
    quiet = _tree(_span("GET"), _span("execute_tool x"), _span("chat slow", secs=2),
                  _span("chat retried", "error"))  # fmt: skip
    assert check_fault(failed, _result(exit_code=1), quiet) == [
        "the run failed, but no span is marked as an error"
    ]
