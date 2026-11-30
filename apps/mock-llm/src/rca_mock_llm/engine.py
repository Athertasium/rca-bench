"""Rule + fault selection, per-fault stats and a bounded call log.

A call is logged as soon as it is decided (``status=None`` while in flight, e.g.
during a fault delay) and completed when the response is built, so a fault
injector can see a timeout fault fire before the client gives up.

Two generation counters keep state clean across admin calls:
  * ``epoch`` (``reset``): completions of calls decided before a reset are dropped.
  * ``faults_version`` (``replace_faults``): old calls still complete in the log,
    but don't touch the new fault set's stats.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace

from rca_mock_llm.config import ChatRule, Fault, MockConfig
from rca_mock_llm.request_view import RequestView, matches

CALL_LOG_SIZE = 1000


@dataclass(frozen=True)
class CallRecord:
    seq: int
    endpoint: str
    model: str
    stub: str | None
    rule: str | None  # chat rule id ("default" when none matched), stub name
    fault: str | None  # fault id that fired
    fault_call: int | None  # which matching call of that fault this was (1-based)
    fault_applied: bool | None  # False: the fault fired but changed nothing (no-op)
    status: int | None  # None while the call is still in flight

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FaultStats:
    matched: int = 0  # calls that matched the fault (counted towards on_calls/times)
    fired: int = 0  # calls the fault was chosen for
    applied: int = 0  # fired calls whose response it actually changed

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class Decision:
    seq: int
    epoch: int
    faults_version: int
    fault: Fault | None
    fault_call: int | None
    occurrence: int  # how often this exact (model, prompt) has been seen, 1-based


class MockEngine:
    """Thread-safe: all mutable state is guarded by one lock."""

    def __init__(self, config: MockConfig, log_size: int = CALL_LOG_SIZE) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._log_size = log_size
        self._epoch = 0
        self._faults_version = 0
        self._clear()

    def _clear(self) -> None:
        self._seq = 0
        self._dropped = 0
        self._fault_counts: dict[str, int] = {}
        self._stats: dict[str, FaultStats] = {f.id: FaultStats() for f in self._config.faults}
        self._occurrences: dict[str, int] = {}
        self._log: OrderedDict[int, CallRecord] = OrderedDict()

    @property
    def config(self) -> MockConfig:
        return self._config

    def knows_model(self, model: str) -> bool:
        return model in self._config.models

    def chat_rule(self, view: RequestView) -> ChatRule | None:
        return next((r for r in self._config.chat if matches(r.match, view)), None)

    def decide(self, view: RequestView) -> Decision:
        """Count the call against every matching fault (the first that triggers wins)
        and log it as in flight."""
        with self._lock:
            self._seq += 1
            chosen: Fault | None = None
            chosen_call: int | None = None
            for fault in self._config.faults:
                if fault.endpoint not in ("any", view.endpoint) or not matches(fault.match, view):
                    continue
                n = self._fault_counts.get(fault.id, 0) + 1
                self._fault_counts[fault.id] = n
                fired = chosen is None and fault.triggers_on(n)
                if fired:
                    chosen, chosen_call = fault, n
                s = self._stats[fault.id]
                self._stats[fault.id] = replace(s, matched=s.matched + 1, fired=s.fired + fired)
            key = _prompt_key(view)
            occurrence = self._occurrences.get(key, 0) + 1
            self._occurrences[key] = occurrence
            decision = Decision(
                self._seq,
                self._epoch,
                self._faults_version,
                chosen,
                chosen_call,
                occurrence,
            )
            self._append(_record(view, decision))
            return decision

    def complete(
        self,
        decision: Decision,
        *,
        rule: str | None,
        status: int,
        fault_applied: bool | None = None,
    ) -> None:
        """Finish a decided call. ``fault_applied`` defaults to True when a fault fired."""
        applied = fault_applied if decision.fault else None
        if decision.fault is not None and applied is None:
            applied = True
        with self._lock:
            if decision.epoch != self._epoch:
                return  # decided before a reset: belongs to a previous run
            pending = self._log.get(decision.seq)
            if pending is not None:
                self._log[decision.seq] = replace(
                    pending, rule=rule, status=status, fault_applied=applied
                )
            fault = decision.fault
            if fault is not None and applied and decision.faults_version == self._faults_version:
                s = self._stats[fault.id]
                self._stats[fault.id] = replace(s, applied=s.applied + 1)

    def _append(self, record: CallRecord) -> None:
        self._log[record.seq] = record
        while len(self._log) > self._log_size:
            self._log.popitem(last=False)
            self._dropped += 1

    def calls(self, since_seq: int = 0, fault: str | None = None) -> list[CallRecord]:
        with self._lock:
            return [
                c
                for c in self._log.values()
                if c.seq > since_seq and (fault is None or c.fault == fault)
            ]

    def dropped(self) -> int:
        """Records evicted from the call log since the last reset."""
        with self._lock:
            return self._dropped

    def fault_stats(self) -> dict[str, FaultStats]:
        with self._lock:
            return dict(self._stats)

    def replace_faults(self, faults: tuple[Fault, ...]) -> None:
        """Swap the fault set; fault counters and stats start from zero."""
        with self._lock:
            self._config = self._config.with_faults(faults)
            self._faults_version += 1
            self._fault_counts = {}
            self._stats = {f.id: FaultStats() for f in faults}

    def reset(self) -> None:
        """Start a new run: clear counters, stats, prompt occurrences and the log."""
        with self._lock:
            self._epoch += 1
            self._clear()


def _prompt_key(view: RequestView) -> str:
    raw = "\x1f".join((view.endpoint, view.model, view.stub or "", view.prompt_text))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _record(view: RequestView, decision: Decision) -> CallRecord:
    return CallRecord(
        seq=decision.seq,
        endpoint=view.endpoint,
        model=view.model,
        stub=view.stub,
        rule=None,
        fault=decision.fault.id if decision.fault else None,
        fault_call=decision.fault_call,
        fault_applied=None,
        status=None,
    )
