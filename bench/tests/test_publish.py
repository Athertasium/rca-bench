from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rca_bench import baselines, cli, config, publish, scoring
from rca_bench.errors import BenchError

AGENT = config.AgentConfig(
    provider="openrouter",
    model="m",
    fallbacks=("nvidia-nemotron",),
    timeout_s=120.0,
    max_attempts=6,
    total_timeout_s=900.0,
    max_steps=20,
    max_tokens=400_000,
    max_output_tokens=8192,
    temperature=None,
    code_sha256="f" * 64,
)


def row(fault: str, *, top1: bool, status: str = "reported", **extra: Any) -> dict[str, Any]:
    return {
        "fault_id": fault,
        "repeat": 1,
        "app": "rag-qa",
        "category": "timeout",
        "outcome": "failed",
        "silent": False,
        "decoys": False,
        "tuned_on": False,
        "status": status,
        "top1": top1,
        "top3": top1,
        "top1_category": top1,
        "top1_culprit": top1,
        "top1_decoy": False,
        "top1_wrong_commit": False,
        "citations": {"cited": 2, "unknown": []},
        "report_attempts": 1,
        "steps": 10,
        "models": {"m": 3},
        "answered_by": "m",
        "tries": 1,
        "cost_usd": 0.0,
        "priced_as_usd": 0.05,
        "duration_s": 100.0,
        **extra,
    }


def score(rows: list[dict[str, Any]], *, complete: bool = True, price: str = "paid-m") -> Any:
    return {
        "price_as": price,
        "complete": complete,
        "pending": [] if complete else ["f9#1"],
        "rows": rows,
    }


def make_run(tmp_path: Path, agent: list[dict[str, Any]], **methods: list[dict[str, Any]]) -> Path:
    out = tmp_path / "run"
    run = config.RunConfig("0123abcd", "2026-12-03T00:00:00+00:00", ("f1", "f2"), 1, AGENT)
    config.save_run(out, run)
    config.write_json(out / scoring.SCORE, score(agent))
    for name, rows in methods.items():
        config.write_json(baselines.directory(out, name) / scoring.SCORE, score(rows))
    return out


AGENT_ROWS = [
    row("f1", top1=True, silent=True, top1_wrong_commit=True, report_attempts=2, tries=2),
    row("f2", top1=False, app="tool-agent", decoys=True, models={"m": 4, "k": 1}),
]
NO_LLM: dict[str, Any] = {"models": {}, "answered_by": "none", "report_attempts": None, "steps": 0}
HEUR_ROWS = [row("f2", top1=True, **NO_LLM), row("f1", top1=False, **NO_LLM)]  # other order


def test_table_from_the_rows(tmp_path: Path) -> None:
    out = make_run(tmp_path, AGENT_ROWS, heuristic=HEUR_ROWS)
    table = publish.build_table(out, "2026-12-04")
    assert table["investigations"] == 2
    agent = table["methods"]["agent"]
    assert agent["all"] == {
        "n": 2, "top1": 1, "top3": 1, "top1_category": 1, "top1_culprit": 1,
        "top1_wrong_commit": 1,
    }  # fmt: skip
    assert agent["silent"]["n"] == 1 and agent["silent"]["top1"] == 1
    assert agent["priced_as_usd"]["mean"] == pytest.approx(0.05)
    assert agent["citations"]["first_submission_accepted"] == 1  # f1 needed 2 attempts
    assert agent["model_calls"] == {"k": 1, "m": 7}
    assert agent["failed_tries"] == 1
    heuristic = table["methods"]["heuristic"]
    assert heuristic["all"]["top1"] == 1 and heuristic["model_calls"] == {}
    assert table["agent_groups"]["app"]["tool-agent"]["n"] == 1
    fault = table["per_fault"][0]
    assert fault["fault_id"] == "f1" and fault["silent"] is True
    assert fault["methods"]["heuristic"]["top1"] is False  # matched by key, not position
    assert table["run"]["agent"]["fallbacks"] == ["nvidia-nemotron"]


def test_refuses_methods_that_are_not_comparable(tmp_path: Path) -> None:
    out = make_run(tmp_path, [*AGENT_ROWS, row("f3", top1=True)], heuristic=HEUR_ROWS)
    with pytest.raises(BenchError, match="1 missing, 0 extra"):
        publish.build_table(out, "x")
    out = make_run(tmp_path, AGENT_ROWS, heuristic=[*HEUR_ROWS, HEUR_ROWS[0]])
    with pytest.raises(BenchError, match="same investigation twice"):
        publish.build_table(out, "x")
    out = make_run(tmp_path, AGENT_ROWS, heuristic=HEUR_ROWS)
    home = baselines.directory(out, "heuristic")
    config.write_json(home / scoring.SCORE, score(HEUR_ROWS, price="other"))
    with pytest.raises(BenchError, match="different --price-as"):
        publish.build_table(out, "x")


def test_refuses_partial_and_unscored(tmp_path: Path) -> None:
    out = make_run(tmp_path, AGENT_ROWS)
    config.write_json(out / scoring.SCORE, score(AGENT_ROWS, complete=False))
    with pytest.raises(BenchError, match="not complete"):
        publish.build_table(out, "x")
    (out / scoring.SCORE).unlink()
    with pytest.raises(BenchError, match="rca-bench score"):
        publish.build_table(out, "x")
    with pytest.raises(BenchError, match="no run"):
        publish.build_table(tmp_path / "missing", "x")


def test_markdown_tables(tmp_path: Path) -> None:
    out = make_run(tmp_path, AGENT_ROWS, heuristic=HEUR_ROWS)
    text = publish.block(publish.build_table(out, "n"))
    assert "**RCA agent: top-1 1/2 (50.0 %), top-3 1/2 (50.0 %)**" in text
    assert "mean cost $0.0500 at paid-m prices, mean time 100 s." in text
    assert "| agent | 1/2 (50.0 %) |" in text
    assert "| 2/2; 1st try 1/2 | $0.0500 / $0.0500 | $0.0000 / $0.0000 |" in text
    assert "| 2/2 (no LLM) | no LLM | no LLM | 100.0 s / 100.0 s |" in text
    assert "| `f1` | rag-qa | timeout | yes | ✓ ¹ | ✗ | 10 | 100 s |" in text
    assert "| app | tool-agent | 0/1 (0.0 %) |" in text
    assert "| heuristic | none: 2 | none |" in text
    assert text.startswith(publish.START) and text.endswith(publish.END)


def test_unknown_values_reach_the_markdown(tmp_path: Path) -> None:
    rows = [row("f1", top1=True, priced_as_usd=None, duration_s=None), row("f2", top1=True)]
    text = publish.block(publish.build_table(make_run(tmp_path, rows), "n"))
    assert "mean cost unknown (1 of 2)" in text
    assert "| ✓ | 10 | ? |" in text


def test_mark_statuses() -> None:
    base = {"status": "reported", "top1": False, "top3": True, "top1_wrong_commit": False}
    assert publish._mark(base) == "top-3"
    assert publish._mark({**base, "status": "invalid_report"}) == "✗ (invalid_report)"
    assert publish._mark({**base, "top1": True}) == "✓"
    assert publish._mark({**base, "top3": False}) == "✗"
    assert publish._mark({**base, "top1": True, "top1_wrong_commit": True}) == "✓ ¹"


def test_formatters() -> None:
    assert publish._usd({"n": 1, "unknown": 1, "mean": 0.0, "p50": 0.0}) == "unknown (1 of 2)"
    assert publish._usd({"n": 0, "unknown": 2, "mean": None, "p50": None}) == "unknown (2 of 2)"
    assert publish._usd({"n": 0, "unknown": 0, "mean": None, "p50": None}) == "n/a"
    assert publish._ratio(0, 0) == "n/a"
    assert publish._secs({"n": 0, "mean": None}) == "n/a"
    assert publish._seconds(None) == "?"


def test_publish_keeps_hand_written_text(tmp_path: Path) -> None:
    out = make_run(tmp_path, AGENT_ROWS, heuristic=HEUR_ROWS)
    results = tmp_path / "results"
    json_path, md_path = publish.publish(out, results, "2026-12-04")
    first = md_path.read_text(encoding="utf-8")
    assert first.startswith("# RCA-Bench results — 2026-12-04")
    assert json.loads(json_path.read_text(encoding="utf-8"))["version"] == publish.VERSION
    edited = first.replace("_Write here", "Retried 1 try.\n\n_Write here") + "\nmore notes\n"
    md_path.write_bytes(edited.replace("\n", "\r\n").encode())  # edited on Windows
    publish.publish(out, results, "2026-12-04")
    again = md_path.read_bytes().decode()
    assert "Retried 1 try." in again and again.endswith("more notes\n")
    assert "\r" not in again and again.count(publish.START) == 1
    assert not list(results.glob("*.tmp"))


@pytest.mark.parametrize(
    "text",
    [
        "hand written only\n",
        f"{publish.START}\nx\n{publish.END}\n{publish.START}\ny\n{publish.END}\n",
        f"{publish.END}\nnotes\n{publish.START}\n",
    ],
    ids=["no-block", "two-blocks", "end-before-start"],
)
def test_publish_refuses_bad_markers(tmp_path: Path, text: str) -> None:
    out = make_run(tmp_path, AGENT_ROWS)
    results = tmp_path / "results"
    results.mkdir()
    (results / "n.md").write_text(text, encoding="utf-8")
    with pytest.raises(BenchError, match="generated block"):
        publish.publish(out, results, "n")
    assert not (results / "n.json").exists()  # nothing written when it refuses


def test_cli_publish(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = make_run(tmp_path, AGENT_ROWS)
    results = tmp_path / "res"
    assert cli.main(["publish", str(out), "r1", "--results-dir", str(results)]) == 0
    assert (results / "r1.json").exists() and (results / "r1.md").exists()
    assert "wrote" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["../escape", "a/b", "trailing.", "CON", "nul.txt", "com1", ""])
def test_cli_rejects_bad_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(SystemExit):
        cli.main(["publish", str(tmp_path), name])


def test_cli_accepts_a_date_name() -> None:
    assert cli._result_name("2026-12-04") == "2026-12-04"
    assert cli._result_name("console") == "console"
