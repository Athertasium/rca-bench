from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rca_bench import results


def truth(fault: str = "f", repeat: int = 1, **extra: Any) -> dict[str, Any]:
    run = {"fault_id": fault, "repeat": repeat, "app": "rag-qa", "scenario": "s"}
    return run | {"trace_id": f"{fault}{repeat}", "valid": True} | extra


def put(slot: results.Slot, status: str = "reported", cost: float = 0.5, **extra: Any) -> None:
    slot.partial.parent.mkdir(parents=True, exist_ok=True)
    data = {"trace_id": slot.truth["trace_id"], "status": status, "cost": {"cost_usd": cost}}
    slot.partial.write_text(json.dumps(data | extra), encoding="utf-8")


def test_slots_go_repeat_by_repeat(tmp_path: Path) -> None:
    runs = [truth("a", 1), truth("a", 2), truth("b", 1), truth("b", 2)]
    labels = [s.label for s in results.slots(tmp_path, {"runs": runs})]
    assert labels == ["[1] a", "[1] b", "[2] a", "[2] b"]


def test_result_is_kept(tmp_path: Path) -> None:
    slot = results.Slot(tmp_path, truth())
    put(slot, steps=4, duration_s=1.5, models={"m": 4})
    assert results.unfinished([slot]) == [slot]
    committed = slot.commit()
    assert committed is not None and slot.result() == committed
    assert results.unfinished([slot]) == []
    row = results.index_row(slot)
    assert (row["status"], row["report"], row["steps"]) == ("reported", "reports/r1/f.json", 4)


def test_agent_failures_are_answers(tmp_path: Path) -> None:
    for status in ("invalid_report", "budget_exhausted", "internal_error"):
        slot = results.Slot(tmp_path, truth(status))
        put(slot, status)
        slot.commit()
        assert results.unfinished([slot]) == []


def test_llm_errors_are_set_aside_and_counted(tmp_path: Path) -> None:
    slot = results.Slot(tmp_path, truth())
    for cost in (0.1, 0.2):
        put(slot, "llm_error", cost)
        assert slot.commit() is not None
        assert slot.result() is None
    assert len(slot.failed()) == 2
    row = results.index_row(slot)
    assert row["status"] == "pending" and row["failed_tries"] == 2
    put(slot, "reported", 0.4)
    slot.commit()
    assert abs(results.spent_usd([slot]) - 0.7) < 1e-9


def test_tries_that_got_going_are_capped(tmp_path: Path) -> None:
    slot = results.Slot(tmp_path, truth())
    for _ in range(results.MAX_TRIES + 1):  # never got a model answer: not a try
        put(slot, "llm_error", steps=0)
        slot.commit()
        slot.record_no_result("setup failed", 1.0, timed_out=False)
    assert slot.result() is None
    put(slot, "llm_error", 0.1, steps=7)
    slot.commit()
    slot.record_no_result("killed", 4500.0, timed_out=True)
    assert slot.result() is None
    put(slot, "llm_error", 0.3, steps=9)
    slot.commit()
    result = slot.result()
    assert result is not None and result["steps"] == 9
    row = results.index_row(slot)
    assert row["status"] == "llm_error" and row["report"].endswith("failed-11.json")
    assert row["failed_tries"] == 10
    assert results.unfinished([slot]) == []
    assert abs(results.spent_usd([slot]) - 2.4) < 1e-9  # nothing counted twice


def test_unusable_output_is_discarded(tmp_path: Path) -> None:
    slot = results.Slot(tmp_path, truth())
    assert slot.commit() is None
    slot.partial.parent.mkdir(parents=True)
    other = {"trace_id": "other", "status": "reported", "cost": {}}
    for text in ("{", "[]", json.dumps(other), json.dumps({"trace_id": "f1", "status": 1})):
        slot.partial.write_text(text, encoding="utf-8")
        assert slot.commit() is None
        assert not slot.partial.exists()


def test_invalid_runs_are_not_investigated(tmp_path: Path) -> None:
    slot = results.Slot(tmp_path, truth(valid=False, trace_id=None))
    assert results.unfinished([slot]) == []
    assert results.index([slot])[0]["status"] == "invalid_run"
