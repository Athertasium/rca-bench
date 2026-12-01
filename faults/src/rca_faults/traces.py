"""Fetch a run's trace from the query API and check it against the fault's ground truth.

Completeness: the app flushes its exporters before it exits and the collector answers
only after queueing, so when the CLI returns every span is in the Redis stream. With the
stream known (`wait_for_drain`), the trace is complete once the worker has drained it
(no entries, none pending: the worker acks + deletes only after its DB commit). Without
it, a trace counts as complete once it has a root span and its span count stayed the
same for `QUIET_POLLS` polls (a heuristic: a stalled worker can fool it).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

import redis

from rca_faults.apps import RunResult
from rca_faults.catalog import FaultSpec, Outcome

POLL_S = 0.25
QUIET_POLLS = 6  # 1.5 s without new spans, when the stream cannot be watched
TRACE_TIMEOUT_S = 60.0
WORKER_GROUP = "rca-workers"  # the ingest worker's default consumer group
SLOW_DECOY_NS = 1_000_000_000  # a "slow" decoy span lasts at least this long


class TraceError(RuntimeError):
    """The trace did not arrive (completely) in time, or the query API failed."""


class _TransientError(TraceError):
    """Worth retrying: the query API is unreachable or answered 5xx."""


def _get(url: str) -> Any | None:
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310 - our query API
            return json.loads(resp.read())
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return None
        cls = _TransientError if err.code >= 500 else TraceError
        raise cls(f"query API {url}: HTTP {err.code}") from err
    except (OSError, urllib.error.URLError) as err:
        raise _TransientError(f"query API {url}: {err}") from err
    except ValueError as err:
        raise TraceError(f"query API {url}: invalid JSON: {err}") from err


def wait_for_drain(
    redis_url: str, stream: str, group: str = WORKER_GROUP, timeout_s: float = TRACE_TIMEOUT_S
) -> None:
    """Block until the worker has committed everything queued on `stream`."""
    client = redis.Redis.from_url(redis_url)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            try:
                pending = client.xpending(stream, group)
                if client.xlen(stream) == 0 and int(pending["pending"]) == 0:
                    return
            except redis.ResponseError:  # the worker has not created its group yet
                pass
            time.sleep(POLL_S)
    except redis.RedisError as err:
        raise TraceError(f"cannot watch stream {stream}: {err}") from err
    finally:
        client.close()
    raise TraceError(f"stream {stream} not drained after {timeout_s:.0f}s (is the worker up?)")


def _root_and_count(tree: Any) -> tuple[bool, int]:
    try:
        if tree["truncated"] or tree["omitted_spans"]:
            raise TraceError(f"trace too large: {tree['omitted_spans']} spans omitted")
        return bool(tree["trace"]["root_span_id"]), len(tree["spans"])
    except (KeyError, TypeError) as err:
        raise TraceError(f"unexpected trace response: {err!r}") from err


def fetch_trace(
    query_url: str, trace_id: str, *, drained: bool = False, timeout_s: float = TRACE_TIMEOUT_S
) -> dict[str, Any]:
    """The complete trace tree. `drained`: the stream is empty, so the first tree with a
    root is complete; otherwise wait until the span count is quiet for QUIET_POLLS polls."""
    url = f"{query_url.rstrip('/')}/api/v1/traces/{trace_id}"
    needed = 1 if drained else QUIET_POLLS
    deadline = time.monotonic() + timeout_s
    last_count, quiet, last_error = -1, 0, ""
    while time.monotonic() < deadline:
        try:
            tree = _get(url)
        except _TransientError as err:
            tree, last_error = None, str(err)
        if tree is not None:
            has_root, count = _root_and_count(tree)
            quiet = quiet + 1 if has_root and count == last_count else int(has_root)
            last_count = count
            if quiet >= needed:
                return dict(tree)
        time.sleep(POLL_S)
    detail = f"; last error: {last_error}" if last_error else ""
    raise TraceError(
        f"trace {trace_id} incomplete after {timeout_s:.0f}s ({last_count} spans){detail}"
    )


def error_span_names(tree: dict[str, Any]) -> list[str]:
    return sorted({s["name"] for s in tree["spans"] if s["status_code"] == "error"})


def check_baseline(result: RunResult, tree: dict[str, Any]) -> list[str]:
    """A healthy run: exit 0, expectation met, no error spans."""
    problems = []
    if result.exit_code != 0:
        problems.append(f"exit code {result.exit_code}")
    if result.expectation_met is not True:
        problems.append(f"expectation not met: {result.output.get('expectation_failures')}")
    errors = error_span_names(tree)
    if errors:
        problems.append(f"error spans: {errors}")
    return problems


def check_fault(fault: FaultSpec, result: RunResult, tree: dict[str, Any]) -> list[str]:
    """Problems with a fault run: the outcome, silence, culprit spans and decoys."""
    problems = _outcome_problems(fault, result)
    errors = set(error_span_names(tree))
    handled = {d.span for d in fault.decoys if d.kind == "handled_error"}
    if fault.silent and errors - handled:
        problems.append(f"silent fault, but error spans: {sorted(errors - handled)}")
    if not fault.silent and fault.outcome is Outcome.WRONG_OUTPUT and not errors - handled:
        problems.append("not silent, but no error spans besides handled decoys")
    if fault.outcome is Outcome.FAILED and not errors - handled:
        problems.append("the run failed, but no span is marked as an error")
    names = {s["name"] for s in tree["spans"]}
    for culprit in fault.culprits:
        if culprit.span and culprit.span not in names:
            problems.append(f"culprit span {culprit.span!r} is not in the trace")
    problems.extend(_decoy_problems(fault, tree))
    return problems


def _outcome_problems(fault: FaultSpec, result: RunResult) -> list[str]:
    if fault.outcome is Outcome.FAILED:
        return [] if result.exit_code != 0 else ["expected the run to fail, but it exited 0"]
    problems = []
    if result.exit_code != 0:
        problems.append(f"expected exit 0 with wrong output, got exit {result.exit_code}")
    if result.expectation_met is not False:
        problems.append("expected wrong output, but the scenario expectation was met")
    return problems


def _decoy_problems(fault: FaultSpec, tree: dict[str, Any]) -> list[str]:
    problems = []
    for decoy in fault.decoys:
        same = [s for s in tree["spans"] if s["name"] == decoy.span]
        if not same:
            problems.append(f"decoy span {decoy.span!r} is not in the trace")
        elif decoy.kind == "slow":
            longest = max(s["end_ns"] - s["start_ns"] for s in same)
            if longest < SLOW_DECOY_NS:
                problems.append(f"decoy {decoy.span!r} is not slow ({longest / 1e9:.2f}s)")
        elif decoy.kind == "handled_error" and not any(s["status_code"] == "error" for s in same):
            problems.append(f"decoy {decoy.span!r} has no handled error")
    return problems
