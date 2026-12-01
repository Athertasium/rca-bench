import json
from pathlib import Path
from typing import Any

import pytest

from rca_rag_qa import cli
from rca_rag_qa.config import Settings
from rca_rag_qa.scenarios import (
    Scenario,
    ScenarioError,
    check_expectations,
    load_scenarios,
)


def _write(tmp_path: Path, scenarios: list[Any]) -> Path:
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps({"scenarios": scenarios}), encoding="utf-8")
    return path


# --- loading ---------------------------------------------------------------------------


def test_bundled_file_loads() -> None:
    scenarios = load_scenarios()
    assert next(iter(scenarios)) == "ingest"
    assert {"warranty", "battery", "returns", "shipping"} <= set(scenarios)
    assert scenarios["warranty"].args == {"question": "How long is the warranty on a Lumen robot?"}


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"id": "Bad Id", "command": "ask", "question": "q"}, "invalid scenario id"),
        ({"id": "a", "command": "delete"}, "unknown command"),
        ({"id": "a", "command": "ask"}, "'question' must be a non-empty string"),
        ({"id": "a", "command": "ask", "question": " "}, "non-empty string"),
        ({"id": "a", "command": "ingest", "question": "q"}, "unknown key"),
        ({"id": "a", "command": "ingest", "description": 3}, "description must be a string"),
        ({"id": "a", "command": "ingest", "expect": []}, "expect must be an object"),
        ({"id": "a", "command": "ingest", "expect": {"regex": {}}}, "unknown expect operator"),
        ({"id": "a", "command": "ingest", "expect": {"equals": 1}}, "non-empty object"),
        ({"id": "a", "command": "ingest", "expect": {"equals": {}}}, "non-empty object"),
        ({"id": "a", "command": "ingest", "expect": {}}, "at least one check"),
        ({"id": "a", "command": "ingest"}, "expect must be an object"),
        ({"id": "a", "command": "ingest", "expect": {"contains": {"x": "s"}}}, "must be strings"),
        ({"id": "a", "command": "ingest", "expect": {"length": {"x": True}}}, "int >= 0"),
        ({"id": "a", "command": "ingest", "expect": {"length": {"x": -1}}}, "int >= 0"),
        ("nope", "must be an object"),
    ],
)
def test_invalid_scenarios_are_rejected(tmp_path: Path, raw: Any, message: str) -> None:
    with pytest.raises(ScenarioError, match=message):
        load_scenarios(_write(tmp_path, [raw]))


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    raw = {"id": "a", "command": "ingest", "expect": {"equals": {"x": 1}}}
    with pytest.raises(ScenarioError, match="duplicate"):
        load_scenarios(_write(tmp_path, [raw, raw]))


def test_unreadable_or_malformed_file(tmp_path: Path) -> None:
    with pytest.raises(ScenarioError, match="cannot read"):
        load_scenarios(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ScenarioError, match="cannot read"):
        load_scenarios(bad)
    bad.write_text('{"scenarios": {}}', encoding="utf-8")
    with pytest.raises(ScenarioError, match="'scenarios' list"):
        load_scenarios(bad)


# --- expectations ----------------------------------------------------------------------


def test_expectations_met() -> None:
    expect: dict[str, dict[str, Any]] = {
        "contains": {"answer": ["TWO-year"], "citations": ["w#0"]},
        "equals": {"invalid_citations": [], "chunks": 9},
        "length": {"citations": 1},
    }
    result = {
        "answer": "a two-year warranty",
        "citations": ("w#0",),
        "invalid_citations": [],
        "chunks": 9,
    }
    assert check_expectations(expect, result) == []


def test_integral_floats_equal_ints_like_javascript() -> None:
    expect: dict[str, dict[str, Any]] = {"equals": {"total": 42, "rows": [{"n": 1}]}}
    assert check_expectations(expect, {"total": 42.0, "rows": [{"n": 1.0}]}) == []
    assert check_expectations(expect, {"total": 42.5, "rows": [{"n": 1}]}) == [
        "total is 42.5, expected 42"
    ]


def test_length_only_counts_strings_and_lists() -> None:
    expect: dict[str, dict[str, Any]] = {"length": {"meta": 1}}
    assert check_expectations(expect, {"meta": {"a": 1}}) == ["meta has no length"]


def test_expectation_failures_are_reported() -> None:
    expect: dict[str, dict[str, Any]] = {
        "contains": {"answer": ["refund"], "citations": ["w#1"], "chunks": ["9"]},
        "equals": {"stored": 1, "missing": 0},
        "length": {"citations": 2, "chunks": 1},
    }
    result = {"answer": "no", "citations": ["w#0"], "chunks": 9, "stored": True}
    assert check_expectations(expect, result) == [
        "answer does not contain 'refund'",
        "citations has no element 'w#1'",
        "chunks is not a string or list",
        "stored is true, expected 1",  # bools are not ints
        "missing missing from result",
        "citations has length 1, expected 2",
        "chunks has no length",
    ]


def test_with_expectations_marks_failed_commands() -> None:
    scenario = Scenario("s", "", "ask", {"question": "q"}, {"equals": {"x": 1}})
    out = cli.with_expectations(scenario, 1, {"trace_id": "t", "error": "boom"})
    assert out["scenario"] == "s" and out["expectation_met"] is False
    assert out["expectation_failures"] == ["command failed"]
    out = cli.with_expectations(scenario, 0, {"trace_id": "t", "x": 1})
    assert out["expectation_met"] is True and out["expectation_failures"] == []


# --- CLI -------------------------------------------------------------------------------


def test_run_list(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--list"])
    assert exc.value.code == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing[0] == {
        "id": "ingest",
        "command": "ingest",
        "description": load_scenarios()["ingest"].description,
    }


def test_run_unknown_scenario_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--scenario", "nope"])
    assert exc.value.code == 2
    assert "unknown scenario 'nope'" in capsys.readouterr().err


def test_run_requires_scenario_or_list() -> None:
    with pytest.raises(SystemExit):
        cli.main(["run"])


def test_main_runs_scenario(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeTelemetry:
        def shutdown(self) -> None:
            pass

    seen: dict[str, Any] = {}

    def fake_run(args: Any, scenario: Scenario | None = None) -> tuple[int, dict[str, Any]]:
        seen.update(command=args.command, question=args.question, scenario=scenario)
        return 0, {
            "trace_id": "t",
            "answer": "a two-year limited warranty",
            "citations": ["warranty#0"],
            "context": ["warranty#0"],
            "invalid_citations": [],
        }

    monkeypatch.setattr(cli, "init_telemetry", FakeTelemetry)
    monkeypatch.setattr(cli, "run_command", fake_run)
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--scenario", "warranty"])
    assert exc.value.code == 0
    assert seen["command"] == "ask" and seen["scenario"].id == "warranty"
    out = json.loads(capsys.readouterr().out)
    assert out["scenario"] == "warranty" and out["expectation_met"] is True


@pytest.mark.integration
def test_every_bundled_scenario_is_healthy(settings: Settings, spans: Any) -> None:
    for scenario in load_scenarios().values():  # file order: ingest first
        spans.clear()
        code, result = cli.run_command(cli.scenario_args(scenario), lambda: settings, scenario)
        out = cli.with_expectations(scenario, code, result)
        assert out["expectation_met"], (scenario.id, out)
        root = spans.by_name()[f"rag-qa {scenario.command}"][0]
        assert root.attributes is not None and root.attributes["rag.scenario"] == scenario.id
