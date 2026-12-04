"""The run loop with the databases, services and fixture replaced by fakes."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rca_bench import cli, config, results, runner, stack, stores
from rca_bench.errors import BenchError
from rca_bench.investigate import AgentTimeoutError, Job
from rca_faults import fixture
from rca_faults.catalog import load_catalog
from rca_llm import LLMSettings

FAULTS = ["rag-min-score-raised", "notes-webhook-outage"]  # with / without a commit
INFRA = runner.Infra("postgresql://u@h/db", "redis://h", {})
AGENT = config.agent_config(
    LLMSettings(provider="fake", model="m"),
    model=None,
    max_steps=20,
    max_tokens=1000,
    max_output_tokens=100,
    temperature=None,
)


def make_truth(repeats: int = 2) -> dict[str, Any]:
    apps = {"rag-min-score-raised": "rag-qa", "notes-webhook-outage": "notes-pipeline"}
    runs = [
        {
            "fault_id": fault,
            "repeat": repeat,
            "app": app,
            "scenario": "s",
            "trace_id": f"{fault}#{repeat}",
            "valid": True,
            "repo": {
                "head": "H1" if app == "rag-qa" else "M",
                "fault_commit": "H1" if app == "rag-qa" else None,
            },
        }
        for fault, app in apps.items()
        for repeat in range(1, repeats + 1)
    ]
    return {
        "fixture": {"main": "M"},
        "setup": [{"app": "rag-qa", "trace_id": "setup-rag"}],
        "baselines": [
            {"app": "rag-qa", "trace_id": "ok-rag"},
            {"app": "notes-pipeline", "trace_id": "ok-notes"},
        ],
        "runs": runs,
    }


class World:
    def __init__(self) -> None:
        self.exposed: list[list[str]] = []
        self.dropped: list[str] = []
        self.injections = 0
        self.has_database = True
        self.truth = make_truth()
        self.manifest = SimpleNamespace(main="M", faults={FAULTS[0]: SimpleNamespace(head="H1")})
        self.checkouts: list[str | None] = []
        self.progress: list[str] = []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> World:
    w = World()

    @contextmanager
    def fake_fixture(_catalog: Any) -> Iterator[Path]:
        yield tmp_path / "work"

    def fake_inject(run: Any, out: Path, *_: Any) -> dict[str, Any]:
        w.injections += 1
        (out / runner.INJECT).mkdir()
        (out / runner.INJECT / "ground_truth.json").write_text(json.dumps(w.truth))
        (out / runner.INJECT / runner.INJECTED).write_text("")
        return w.truth

    def fake_checkout(fault: str | None, work: Path) -> Path:
        w.checkouts.append(fault)
        return work

    monkeypatch.setattr(runner, "fixture_dir", fake_fixture)
    monkeypatch.setattr(runner, "inject", fake_inject)
    monkeypatch.setattr(fixture, "load_manifest", lambda _work: w.manifest)
    monkeypatch.setattr(fixture, "checkout", fake_checkout)
    monkeypatch.setattr(stores, "exclusive", lambda *_: nullcontext())
    monkeypatch.setattr(stores, "exists", lambda *_: w.has_database)
    monkeypatch.setattr(stores, "create", lambda _admin, name: f"url/{name}")
    monkeypatch.setattr(stores, "drop", lambda _admin, name: w.dropped.append(name))
    monkeypatch.setattr(stores, "expose", lambda _s, _v, ids: w.exposed.append(list(ids)))
    monkeypatch.setattr(stack, "query_api", lambda *_: nullcontext("http://query"))
    return w


Answer = Callable[[Job], dict[str, Any] | None]


def agent(answer: Answer) -> Callable[[Job, Path], str | None]:
    def investigate(job: Job, out: Path) -> str | None:
        data = answer(job)
        if data is None:
            return "boom"
        base = {"trace_id": job.trace_id, "status": "reported", "cost": {"cost_usd": 0.5}}
        out.write_text(json.dumps(base | data), encoding="utf-8")
        return None

    return investigate


def go(world: World, out: Path, answer: Answer, **limits: Any) -> str:
    run = config.load_run(out)
    if run is None:
        run = config.new_run(FAULTS, 2, AGENT)
        config.save_run(out, run)
    return runner.execute(
        run, out, load_catalog(), INFRA, agent(answer), runner.Limits(**limits),
        world.progress.append,
    )  # fmt: skip


def statuses(out: Path) -> list[str]:
    return [r["status"] for r in json.loads((out / results.INDEX).read_text())]


def test_complete_run(world: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    seen: list[Job] = []

    def answer(job: Job) -> dict[str, Any]:
        seen.append(job)
        return {}

    assert go(world, out, answer) == "complete"
    assert statuses(out) == ["reported"] * 4
    assert [j.trace_id for j in seen] == [f"{f}#{r}" for r in (1, 2) for f in FAULTS]
    # the agent sees the healthy runs of the app and the investigated trace only
    assert world.exposed[0] == ["setup-rag", "ok-rag", "rag-min-score-raised#1"]
    assert world.exposed[1] == ["ok-notes", "notes-webhook-outage#1"]
    assert world.checkouts[:2] == ["rag-min-score-raised", None]
    assert all(d.endswith("_view") for d in world.dropped)
    assert "4 reported; $2.0000" in cli.summary(out)
    # nothing left to do
    assert go(world, out, lambda job: pytest.fail("investigated again")) == "complete"
    assert world.injections == 1


def test_pause_on_llm_errors_and_resume(world: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    calls: list[str] = []

    def quota(job: Job) -> dict[str, Any]:
        calls.append(job.trace_id)
        return {} if len(calls) == 1 else {"status": "llm_error", "error": "429 quota"}

    assert go(world, out, quota, max_llm_errors=2) == "paused"
    assert len(calls) == 3
    assert statuses(out) == ["reported", "pending", "pending", "pending"]
    assert any("429 quota" in line for line in world.progress)
    assert go(world, out, lambda job: {}) == "complete"
    assert statuses(out) == ["reported"] * 4
    assert world.injections == 1
    assert len(list((out / "reports").rglob("*.failed-1.json"))) == 2


def test_single_failure_leaves_the_run_paused(world: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    answers: Iterator[dict[str, Any] | None] = iter([None, {}, {}, {}])
    assert go(world, out, lambda job: next(answers)) == "paused"
    assert statuses(out) == ["pending", "reported", "reported", "reported"]
    assert any("boom" in line for line in world.progress)


def test_cost_limit_counts_earlier_spending(world: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert go(world, out, lambda job: {}, max_cost_usd=0.9) == "paused"
    assert statuses(out) == ["reported", "reported", "pending", "pending"]
    assert go(world, out, lambda job: {}, max_cost_usd=0.9) == "paused"
    assert statuses(out).count("reported") == 2


def test_batches(world: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert go(world, out, lambda job: {}, batch=3) == "paused"
    assert statuses(out) == ["reported"] * 3 + ["pending"]
    assert go(world, out, lambda job: {}, batch=3) == "complete"
    assert world.injections == 1


def test_view_is_dropped_when_the_harness_fails(world: World, tmp_path: Path) -> None:
    def crash(job: Job) -> dict[str, Any]:
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        go(world, tmp_path / "out", crash)
    assert len(world.dropped) == 1


def test_one_bad_slot_does_not_block_the_others(world: World, tmp_path: Path) -> None:
    answers = iter([BenchError("trace missing"), AgentTimeoutError("too long")])

    def answer(job: Job) -> dict[str, Any]:
        error = next(answers, None)
        if error is not None:
            raise error
        return {}

    out = tmp_path / "out"
    assert go(world, out, answer) == "paused"
    assert statuses(out) == ["pending", "pending", "reported", "reported"]
    stubs = [json.loads(p.read_text()) for p in (out / "reports" / "r1").glob("*.failed-1.json")]
    assert {s["error"]: s["timed_out"] for s in stubs} == {"trace missing": False, "too long": True}


def test_invalid_injections_are_skipped(world: World, tmp_path: Path) -> None:
    world.truth["runs"][0] |= {"valid": False, "trace_id": None}
    out = tmp_path / "out"
    assert go(world, out, lambda job: {}) == "complete"
    assert statuses(out).count("invalid_run") == 1
    assert any("rag-min-score-raised#1" in line for line in world.progress)


def test_resume_refuses_other_code_or_missing_traces(world: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    go(world, out, lambda job: None, max_llm_errors=1)
    world.has_database = False
    with pytest.raises(BenchError, match="are gone"):
        go(world, out, lambda job: {})
    world.manifest.faults[FAULTS[0]].head = "other"
    with pytest.raises(BenchError, match="its commit changed"):
        go(world, out, lambda job: {})
    world.manifest.main = "other"
    with pytest.raises(BenchError, match="apps changed"):
        go(world, out, lambda job: {})


def test_incomplete_ground_truth(tmp_path: Path) -> None:
    run = config.new_run(FAULTS, 2, AGENT)
    truth = make_truth()
    runner.check_truth(run, truth)
    with pytest.raises(BenchError, match="3/4"):
        runner.check_truth(run, truth | {"runs": truth["runs"][:3]})
    with pytest.raises(BenchError, match="unreadable"):
        runner.load_truth(tmp_path)


def test_injection_never_replaces_reports(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    run = config.new_run(FAULTS, 1, AGENT)
    with pytest.raises(BenchError, match="no finished injection"):
        runner.inject(run, tmp_path, INFRA, tmp_path, print)


# --- cli ----------------------------------------------------------------------------------


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("LLM_MODEL", "m")


def test_cli_run(
    fake_llm: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    outcomes = iter(["paused", "complete"])
    monkeypatch.setattr(runner, "execute", lambda *_: next(outcomes))
    out = tmp_path / "out"
    argv = ["run", "--faults", "notes-webhook-outage", "--repeats", "1", "--out", str(out)]
    assert cli.main(argv) == cli.EXIT_PAUSED
    assert "to continue" in capsys.readouterr().out
    assert cli.main(argv) == 0
    assert cli.main([*argv, "--model", "other"]) == 2
    assert "other settings" in capsys.readouterr().err
    assert cli.main(["status", str(out)]) == 0
    assert "nothing investigated yet" in capsys.readouterr().out


def test_cli_refuses_foreign_directories(
    fake_llm: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "file").write_text("x")
    assert cli.main(["run", "--out", str(tmp_path)]) == 2
    assert cli.main(["status", str(tmp_path)]) == 2
    assert "holds no run" in capsys.readouterr().err


def test_cli_clean(tmp_path: Path, world: World, capsys: pytest.CaptureFixture[str]) -> None:
    run = config.new_run(FAULTS, 1, AGENT)
    config.save_run(tmp_path, run)
    assert cli.main(["clean", str(tmp_path)]) == 0
    assert world.dropped == [run.database, f"{run.database}_view"]


@pytest.mark.parametrize("bad", [["--repeats", "0"], ["--max-cost", "0"], ["--max-cost", "nan"]])
def test_cli_bad_numbers(bad: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["run", *bad])
