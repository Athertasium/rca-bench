"""Result files of a run.

    reports/r<repeat>/<fault>.json             the agent's result, untouched
    reports/r<repeat>/<fault>.failed-<n>.json  tries that did not finish
    reports.json                               one row per investigation (index)

`llm_error` (provider) and `no_result` (no result file: timeout, setup error) are set
aside and tried again when the run is resumed. But long investigations of hard faults are
the likeliest to hit a provider timeout, and repeating those until one succeeds would
flatter the agent: so a try in which the agent really got going (a model answered, or it
ran into the time limit) counts, and after MAX_TRIES of them the last one is the answer.
Tries that never got a model answer (quota used up, service down) do not count. Every
other status, including a crash of the agent, is an answer at once.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPORTS = "reports"
INDEX = "reports.json"
NO_RESULT = "no_result"
RETRY_STATUSES = frozenset({"llm_error", NO_RESULT})
MAX_TRIES = 3


@dataclass(frozen=True)
class Slot:
    """One planned investigation: a fault run and where its result goes."""

    out: Path
    truth: Mapping[str, Any]  # a run of ground_truth.json

    @property
    def fault_id(self) -> str:
        return str(self.truth["fault_id"])

    @property
    def repeat(self) -> int:
        return int(self.truth["repeat"])

    @property
    def label(self) -> str:
        return f"[{self.repeat}] {self.fault_id}"

    @property
    def path(self) -> Path:
        return self.out / REPORTS / f"r{self.repeat}" / f"{self.fault_id}.json"

    @property
    def partial(self) -> Path:
        return self.path.with_name(f"{self.fault_id}.partial")

    def result(self) -> dict[str, Any] | None:
        """The answer; None while there is none yet."""
        return self.answer()[1]

    def answer(self) -> tuple[Path | None, dict[str, Any] | None]:
        result = _read(self.path, self.truth["trace_id"])
        if result is not None:
            return self.path, result
        tries = [(p, r) for p, r in self._failed_tries() if counts_as_try(r)]
        return tries[-1] if len(tries) >= MAX_TRIES else (None, None)

    def _failed_paths(self) -> list[Path]:
        paths = self.path.parent.glob(f"{self.fault_id}.failed-*.json")
        return sorted(paths, key=lambda p: int(p.stem.rpartition("-")[2]))

    def _failed_tries(self) -> list[tuple[Path, dict[str, Any]]]:
        found = ((p, _read(p, self.truth["trace_id"])) for p in self._failed_paths())
        return [(p, r) for p, r in found if r is not None]

    def failed(self) -> list[dict[str, Any]]:
        """Every unfinished try (the last one may be the answer)."""
        return [r for _, r in self._failed_tries()]

    def commit(self) -> dict[str, Any] | None:
        """Turn the agent's finished output (`partial`) into this slot's result."""
        result = _read(self.partial, self.truth["trace_id"])
        if result is None:
            self.partial.unlink(missing_ok=True)
            return None
        target = self.path
        if result["status"] in RETRY_STATUSES:
            n = len(self._failed_paths()) + 1
            target = self.path.with_name(f"{self.fault_id}.failed-{n}.json")
        self.partial.replace(target)
        return result

    def record_no_result(self, problem: str, duration_s: float, *, timed_out: bool) -> None:
        """Keep a trace of a try that left no result (its cost is unknown)."""
        data = {
            "trace_id": self.truth["trace_id"],
            "status": NO_RESULT,
            "error": problem,
            "timed_out": timed_out,
            "duration_s": round(duration_s, 3),
            "cost": {"cost_usd": None},
        }
        self.partial.parent.mkdir(parents=True, exist_ok=True)
        self.partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.commit()


def counts_as_try(result: Mapping[str, Any]) -> bool:
    return bool(result.get("steps") or result.get("timed_out"))


def _read(path: Path, trace_id: Any) -> dict[str, Any] | None:
    """A complete result of this very trace, else None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("trace_id") != trace_id:
        return None
    if not isinstance(data.get("status"), str) or not isinstance(data.get("cost"), dict):
        return None
    return data


def slots(out: Path, ground_truth: Mapping[str, Any]) -> list[Slot]:
    """Repeat by repeat, so that an unfinished run has whole repeats first."""
    runs = sorted(ground_truth["runs"], key=lambda r: int(r["repeat"]))  # stable
    return [Slot(out, run) for run in runs]


def unfinished(planned: Iterable[Slot]) -> list[Slot]:
    return [s for s in planned if s.truth["valid"] and s.result() is None]


def cost_usd(result: Mapping[str, Any]) -> float:
    return float(result["cost"].get("cost_usd") or 0.0)


def spent_usd(planned: Iterable[Slot]) -> float:
    total = 0.0
    for slot in planned:
        done = _read(slot.path, slot.truth["trace_id"])
        total += sum(map(cost_usd, slot.failed())) + (cost_usd(done) if done else 0.0)
    return total


def index_row(slot: Slot) -> dict[str, Any]:
    truth = slot.truth
    path, result = slot.answer()
    failed = [r for r in slot.failed() if r != result]
    row: dict[str, Any] = {
        "fault_id": slot.fault_id,
        "repeat": slot.repeat,
        "app": truth["app"],
        "scenario": truth["scenario"],
        "trace_id": truth["trace_id"],
        "failed_tries": len(failed),
        "failed_tries_cost_usd": sum(map(cost_usd, failed)),
    }
    if not truth["valid"]:
        return row | {"status": "invalid_run"}
    if result is None or path is None:
        return row | {"status": "pending"}
    return row | {
        "status": result["status"],
        "report": path.relative_to(slot.out).as_posix(),
        "steps": result.get("steps"),
        "duration_s": result.get("duration_s"),
        "cost": result["cost"],
        "models": result.get("models"),
    }


def index(planned: Iterable[Slot]) -> list[dict[str, Any]]:
    return [index_row(s) for s in planned]
