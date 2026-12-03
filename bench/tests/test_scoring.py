from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from rca_agent.report import Hypothesis
from rca_bench import cli, config, judge, results, runner, scoring, stores
from rca_bench.errors import BenchError
from rca_llm import (
    FakeProvider,
    LLMClient,
    LLMSettings,
    ModelPrice,
    PermanentError,
    PriceTable,
    ProviderResponse,
    ToolUseBlock,
    Usage,
)

SPAN = "a" * 16
TUNED, HELD = "rag-min-score-raised", "rag-chat-timeout"
RIGHT = {"category": "timeout", "culprit": {"span_name": "chat"}}
HALF = {"category": "other", "culprit": {"span_name": "chat"}}
WRONG = {"category": "other", "culprit": {"span_name": "db"}}
USAGE = {"input_tokens": 1_000_000, "output_tokens": 0}


def truth(fault: str = HELD, repeat: int = 1, **extra: Any) -> dict[str, Any]:
    run = {
        "fault_id": fault,
        "repeat": repeat,
        "app": "rag-qa",
        "category": "timeout",
        "accepted_categories": ["timeout"],
        "root_cause": "chat is slow",
        "culprits": [{"span": "chat"}],
        "decoys": [],
        "outcome": "failed",
        "silent": False,
        "repo": {"fault_commit": None},
        "trace_id": f"{fault}{repeat}",
        "valid": True,
    }
    return run | extra


def put(
    slot: results.Slot, *top3: Mapping[str, Any], status: str = "reported", **extra: Any
) -> None:
    slot.partial.parent.mkdir(parents=True, exist_ok=True)
    ranked = [{"statement": "s", "span_ids": [SPAN], "confidence": 0.3, **h} for h in top3]
    data = {
        "trace_id": slot.truth["trace_id"],
        "status": status,
        "report": {"top3": ranked, "evidence": [{"claim": "c", "span_ids": [SPAN]}]},
        "cost": {"cost_usd": 0.5, "unpriced_calls": 0, "usage": USAGE},
        "report_attempts": 1,
        "steps": 10,
        "duration_s": 60.0,
        "models": {"m": 10},
    }
    slot.partial.write_text(json.dumps(data | extra), encoding="utf-8")
    slot.commit()


def slots(out: Path, *runs: dict[str, Any]) -> list[results.Slot]:
    return results.slots(out, {"runs": list(runs)})


def spans_for(*planned: results.Slot) -> dict[str, dict[str, str]]:
    return {s.truth["trace_id"]: {SPAN: "chat"} for s in planned}


def test_accuracy_counts_unreported_answers_as_misses(tmp_path: Path) -> None:
    planned = slots(
        tmp_path,
        *(truth(HELD, r) for r in (1, 2, 3)),
        *(truth(TUNED, r) for r in (1, 2, 3)),
    )
    by = {s.label: s for s in planned}
    put(by[f"[1] {HELD}"], RIGHT)
    put(by[f"[2] {HELD}"], WRONG, RIGHT)
    put(by[f"[3] {HELD}"], status="budget_exhausted", report=None)
    for r in (1, 2, 3):
        put(by[f"[{r}] {TUNED}"], RIGHT)
    score = scoring.score_run(planned, spans_for(*planned))
    assert score["complete"] and score["overall"]["n"] == 6
    assert score["overall"]["top1"] == pytest.approx(4 / 6)
    assert score["overall"]["top3"] == pytest.approx(5 / 6)
    assert score["groups"]["tuned_on"]["false"]["top1"] == pytest.approx(1 / 3)
    assert score["groups"]["tuned_on"]["true"]["top1"] == 1
    assert score["per_fault"][HELD]["top1"] == 1 and score["per_fault"][HELD]["n"] == 3
    spread = score["repeats"]
    assert [r["top1"] for r in spread["repeats"].values()] == [1.0, 0.5, 0.5]
    assert spread["faults_in_every_repeat"] == 2
    assert spread["top1_stdev"] == pytest.approx(0.288675, abs=1e-5)
    assert spread["unstable_faults"] == [HELD]
    assert score["statuses"] == {"reported": 5, "budget_exhausted": 1}
    assert "judged_top1" not in score["overall"] and score["judge"] is None
    assert "held out" in scoring.text(score)


def test_pending_and_invalid_runs_are_left_out_visibly(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth("a1b"), truth("pend"), truth("bad", valid=False, trace_id=None))
    put(planned[0], RIGHT)
    score = scoring.score_run(planned, spans_for(planned[0]))
    assert not score["complete"]
    assert score["pending"] == ["[1] pend"] and score["invalid_runs"] == ["[1] bad"]
    assert score["overall"]["n"] == 1
    assert (score["answered"], score["planned"]) == (1, 2)
    assert "PARTIAL: 1 of 2" in scoring.text(score) and "[1] bad" in scoring.text(score)


def test_nothing_answered(tmp_path: Path) -> None:
    score = scoring.score_run(slots(tmp_path, truth()), {})
    assert score["overall"]["top1"] is None and score["repeats"]["top1_stdev"] is None
    assert "n/a" in scoring.text(score)


def test_citations_are_checked_against_the_trace(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth("one"), truth("two"), truth("three"))
    for slot in planned:
        put(slot, RIGHT, report_attempts=2 if slot.fault_id == "two" else 1)
    spans = {"one1": {SPAN: "chat"}, "two1": {"b" * 16: "chat"}}  # three: trace gone
    cited = scoring.score_run(planned, spans)["citations"]
    assert cited == {
        "reports": 3,
        "unverified_reports": 1,
        "cited": 2,
        "not_in_trace": 1,
        "fully_valid_reports": 1,
        "first_submission_accepted": 2,
        "submitted": 3,
    }


def test_cost_and_time(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth("f-a"), truth("f-b"), truth("f-c"), truth("f-d"))
    put(planned[0], RIGHT, duration_s=10.0)
    put(planned[1], RIGHT, duration_s=20.0, cost={"cost_usd": 1.0, "usage": USAGE})
    put(planned[2], RIGHT, duration_s=60.0, cost={"cost_usd": 0.1, "unpriced_calls": 2})
    put(planned[3], RIGHT, duration_s=None, cost={"cost_usd": None})
    price = ModelPrice(input_per_mtok=2.0, output_per_mtok=1.0)
    score = scoring.score_run(planned, {}, price=price)
    assert score["duration_s"]["p50"] == 20 and score["duration_s"]["mean"] == 30
    cost = score["cost_usd"]  # partly or wholly unpriced = unknown, never $0
    assert (cost["mean"], cost["n"], cost["unknown"]) == (0.75, 2, 2)
    assert (score["priced_as_usd"]["mean"], score["priced_as_usd"]["unknown"]) == (2.0, 2)
    assert "2 unknown" in scoring.text(score | {"price_as": "m"})


def test_failed_tries_count_as_spending(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth())
    put(planned[0], status="llm_error", report=None)
    put(planned[0], status="llm_error", report=None, steps=0, cost={"cost_usd": 0.0})
    put(planned[0], RIGHT)
    score = scoring.score_run(planned, {})
    assert score["failed_tries"] == 2 and score["spent_usd_known"] == 1.0
    row = score["rows"][0]
    assert (row["tries"], row["cost_usd"]) == (2, 1.0)
    assert (row["duration_s"], row["last_try_duration_s"]) == (120.0, 60.0)


def test_a_killed_try_makes_the_cost_unknown(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth())
    planned[0].record_no_result("killed", 4500.0, timed_out=True)
    put(planned[0], RIGHT)
    score = scoring.score_run(planned, {})
    assert score["rows"][0]["cost_usd"] is None and score["tries_of_unknown_cost"] == 1
    assert score["rows"][0]["duration_s"] == 4560.0
    assert "1 tries of unknown cost" in scoring.text(score)


def test_free_and_mixed_models_are_visible(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth("f-a"), truth("f-b"))
    free = {"cost_usd": 0.0, "usage": USAGE}
    put(planned[0], RIGHT, cost=free)
    put(planned[1], WRONG, cost=free, models={"k": 3})
    score = scoring.score_run(planned, spans_for(*planned))
    assert score["groups"]["answered_by"]["m"]["top1"] == 1
    assert score["groups"]["answered_by"]["k"]["top1"] == 0
    text = scoring.text(score)
    assert "MIXED MODELS" in text and "free routes" in text


def test_spread_ignores_faults_missing_from_a_repeat(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth("f-a", 1), truth("f-a", 2), truth("f-b", 1))
    put(planned[0], RIGHT)
    put(planned[1], RIGHT)
    put(planned[2], WRONG)
    score = scoring.score_run(planned, spans_for(*planned))
    assert score["repeats"]["faults_in_every_repeat"] == 1
    assert score["repeats"]["top1_stdev"] == pytest.approx(0.70711, abs=1e-5)


def test_unreadable_usage(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth())
    put(planned[0], RIGHT, cost={"cost_usd": 0.1, "usage": {"x": 1}})
    with pytest.raises(BenchError, match="usage"):
        scoring.score_run(planned, {}, price=ModelPrice(1.0, 1.0))


def test_unreadable_report_is_an_error_not_a_miss(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth())
    put(planned[0], {"category": "nonsense", "culprit": {"span_name": "chat"}})
    with pytest.raises(BenchError, match="unreadable report"):
        scoring.score_run(planned, {})


def test_judge_only_moves_the_judged_numbers(tmp_path: Path) -> None:
    planned = slots(tmp_path, truth("half"), truth("wrong"), truth("right"), truth("mute"))
    put(planned[0], HALF, RIGHT)
    put(planned[1], WRONG)
    put(planned[2], RIGHT, HALF)
    put(planned[3], HALF)
    asked: list[str] = []

    def fake(run: Mapping[str, Any], _h: Hypothesis) -> judge.Verdict | None:
        asked.append(run["fault_id"])
        return None if run["fault_id"] == "mute" else judge.Verdict(True, "same", "j")

    score = scoring.score_run(planned, spans_for(*planned), judge=fake)
    assert asked == ["half", "mute"]  # not the wrong one, nothing below a hit
    assert score["overall"]["top1"] == 0.25 and score["overall"]["judged_top1"] == 0.5
    assert score["overall"]["top3"] == score["overall"]["judged_top3"] == 0.5
    assert score["judge"] == {"asked": 2, "same": 1, "unanswered": 1}
    assert "with LLM judge" in scoring.text(score)


def test_spans_survive_clean(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def read(ids: Sequence[str]) -> dict[str, dict[str, str]]:
        calls.append(list(ids))
        return {"t1": {SPAN: "chat"}}

    assert scoring.load_spans(tmp_path, ["t1", "t2"], read) == {"t1": {SPAN: "chat"}}
    assert scoring.load_spans(tmp_path, ["t1"], read) == {"t1": {SPAN: "chat"}}
    assert calls == [["t1", "t2"]]
    (tmp_path / scoring.SPANS).write_text("{")
    with pytest.raises(BenchError):
        scoring.load_spans(tmp_path, ["t1"], None)


# --- the judge ----------------------------------------------------------------------------


def verdict_call(**data: Any) -> ProviderResponse:
    call = ToolUseBlock("1", "verdict", data)
    return ProviderResponse("m", (call,), "tool_use", Usage())


def hypothesis() -> Hypothesis:
    return Hypothesis.model_validate(
        {**HALF, "statement": "chat timed out", "span_ids": [SPAN], "confidence": 0.5}
    )


def test_judge_remembers_verdicts_but_not_failures(tmp_path: Path) -> None:
    script: list[ProviderResponse | Exception] = [
        PermanentError("down"),
        verdict_call(reason="no bool", same_root_cause="yes"),
        verdict_call(reason="same defect", same_root_cause=True),
    ]
    provider = FakeProvider(script)
    ask = judge.cached_judge(tmp_path, "m", lambda: LLMClient(provider, PriceTable({})))
    assert ask(truth(), hypothesis()) is None
    assert ask(truth(), hypothesis()) is None
    for _ in range(2):  # the second one costs no call (the script is empty)
        assert ask(truth(), hypothesis()) == judge.Verdict(True, "same defect", "m")
    (tmp_path / judge.VERDICTS).write_text('{"k": {"x": 1}}')
    with pytest.raises(BenchError):
        ask(truth(), hypothesis())


def test_judge_sees_the_answer_but_no_confidence() -> None:
    text = judge.prompt(truth(), hypothesis())
    assert "chat is slow" in text and "chat timed out" in text
    assert "confidence" not in text and HELD not in text


# --- the command --------------------------------------------------------------------------


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    agent = config.agent_config(
        LLMSettings(provider="fake", model="m"), model=None, max_steps=20, max_tokens=1000,
        max_output_tokens=100, temperature=None,
    )  # fmt: skip
    config.save_run(tmp_path, config.new_run([HELD], 1, agent))
    monkeypatch.setattr(stores, "exists", lambda *_: True)
    monkeypatch.setattr(stores, "read_spans", lambda *_: {f"{HELD}1": {SPAN: "chat"}})
    return tmp_path


def inject(out: Path) -> None:
    runs = {"runs": [truth()]}
    config.write_json(out / runner.INJECT / "ground_truth.json", runs)
    (out / runner.INJECT / runner.INJECTED).write_text("")


def test_score_command(run_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["score", str(run_dir)]) == 2  # not injected
    inject(run_dir)
    put(slots(run_dir, truth())[0], RIGHT)
    nemotron = "nvidia/nemotron-3-ultra-550b-a55b"
    assert cli.main(["score", str(run_dir), "--price-as", nemotron]) == 0
    score = json.loads((run_dir / scoring.SCORE).read_text(encoding="utf-8"))
    assert score["overall"]["top1"] == 1 and score["citations"]["fully_valid_reports"] == 1
    assert score["priced_as_usd"]["mean"] == pytest.approx(0.5)
    assert "top-1 100.0%" in capsys.readouterr().out


def test_score_command_rejects_unusable_prices(run_dir: Path) -> None:
    inject(run_dir)
    for model in ("no-such-model", "claude-haiku-5-5"):  # the latter is tiered by call size
        assert cli.main(["score", str(run_dir), "--price-as", model]) == 2


def test_score_command_without_the_trace_store(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inject(run_dir)
    put(slots(run_dir, truth())[0], RIGHT)
    monkeypatch.setattr(stores, "exists", lambda *_: False)
    assert cli.main(["score", str(run_dir)]) == 0
    score = json.loads((run_dir / scoring.SCORE).read_text(encoding="utf-8"))
    assert score["citations"]["unverified_reports"] == 1
