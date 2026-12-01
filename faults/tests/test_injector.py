import copy
import json
from pathlib import Path
from typing import Any

import pytest

from rca_faults import injector
from rca_faults.apps import RunResult
from rca_faults.catalog import Catalog, parse_catalog
from rca_faults.fixture import FaultBranch, Manifest
from rca_faults.injector import Injector, InjectorConfig, InjectorError
from rca_faults.traces import TraceError

COMMIT_FAULT: dict[str, Any] = {
    "id": "rag-commit",
    "app": "rag-qa",
    "scenario": "warranty",
    "category": "bad_deploy",
    "title": "t",
    "root_cause": "r",
    "mechanism": {"commit": True, "env": {"RAG_SERVICE_VERSION": "1.1.0"}},
    "outcome": "wrong_output",
    "silent": True,
    "culprit": {"span": "rag.retrieve", "file": "apps/rag-qa/x.py", "commit": "fault"},
    "accepted": {"categories": ["bad_deploy"], "culprits": [{"file": "apps/rag-qa/x.py"}]},
}
ENV_FAULT: dict[str, Any] = {
    "id": "notes-env",
    "app": "notes-pipeline",
    "scenario": "launch-review",
    "category": "misconfiguration",
    "title": "t",
    "root_cause": "r",
    "mechanism": {
        "env": {"NOTES_WEBHOOK_URL": "${MOCK_LLM_URL}/stub/x"},
        "mock_faults": [{"id": "m", "endpoint": "chat", "delay_ms": 10}],
    },
    "outcome": "failed",
    "culprit": {"config_key": "NOTES_WEBHOOK_URL"},
    "accepted": {"categories": ["misconfiguration"]},
}
MANIFEST = Manifest(
    source_head="src",
    source_dirty=False,
    main="mainsha",
    faults={"rag-commit": FaultBranch("fault/rag-commit", "faultsha", "headsha")},
)


def _catalog(*faults: dict[str, Any]) -> Catalog:
    return parse_catalog(
        {
            "version": 1,
            "run_env": {
                "rag-qa": {"DEPLOYMENT_ID": "d1"},
                "notes-pipeline": {"N": "${MOCK_LLM_URL}"},
            },
            "faults": [copy.deepcopy(f) for f in faults] or [COMMIT_FAULT, ENV_FAULT],
        }
    )


class FakeMock:
    def __init__(self, app: str, log: Path) -> None:
        self.app, self.url, self.prepared = app, f"http://mock-{app}", []  # type: ignore[var-annotated]

    def __enter__(self) -> "FakeMock":
        CALLS.append(("mock-start", self.app))
        return self

    def __exit__(self, *exc: object) -> None:
        CALLS.append(("mock-stop", self.app))

    def prepare(self, faults: Any) -> None:
        CALLS.append(("prepare", self.app, [f.id for f in faults]))


CALLS: list[tuple[Any, ...]] = []
APPS_BY_TRACE: dict[str, str] = {}


def is_fault_trace(trace_id: str) -> bool:
    runs = [c for c in CALLS if c[0] == "run"]
    return bool(runs[int(trace_id[1:])][4])


ENVS: dict[str, dict[str, str]] = {}


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    CALLS.clear()
    ENVS.clear()
    APPS_BY_TRACE.clear()
    state: dict[str, Any] = {"bad_fault": False, "bad_healthy": None}

    def run_scenario(app: str, tree: Path, scenario: str, env: dict[str, str]) -> RunResult:
        is_fault = "RAG_SERVICE_VERSION" in env or "NOTES_WEBHOOK_URL" in env
        n = sum(1 for c in CALLS if c[0] == "run")
        CALLS.append(("run", app, scenario, tree.name, is_fault))
        ENVS[f"{app}/{scenario}/{'fault' if is_fault else 'healthy'}"] = env
        healthy_bad = state["bad_healthy"] == scenario and not is_fault
        if is_fault:
            exit_code = 1 if app == "notes-pipeline" else 0
            met = False
        else:
            exit_code, met = (1, False) if healthy_bad else (0, True)
        APPS_BY_TRACE[f"t{n}"] = app
        return RunResult(
            app, scenario, exit_code, 0.5, {"trace_id": f"t{n}", "expectation_met": met}, ""
        )

    def fetch_trace(query_url: str, trace_id: str, drained: bool = False) -> dict[str, Any]:
        CALLS.append(("fetch", drained))
        spans = [{"name": "rag.retrieve", "status_code": "unset", "start_ns": 0, "end_ns": 1}]
        if APPS_BY_TRACE.get(trace_id) == "notes-pipeline" and is_fault_trace(trace_id):
            spans = [*spans, {"name": "POST", "status_code": "error", "start_ns": 0, "end_ns": 1}]
        if state["bad_fault"]:
            spans = []
        return {"trace": {"root_span_id": "r"}, "spans": spans}

    def checkout(fault_id: str | None = None, **_: Any) -> Path:
        return tmp_path / (fault_id or "main")

    monkeypatch.setattr(injector, "MockLLM", FakeMock)
    monkeypatch.setattr("rca_faults.apps.run_scenario", run_scenario)
    monkeypatch.setattr("rca_faults.apps.scenario_setup",
                        lambda tree, app: ["ingest"] if app == "rag-qa" else [])  # fmt: skip
    monkeypatch.setattr("rca_faults.traces.fetch_trace", fetch_trace)
    monkeypatch.setattr(injector, "checkout", checkout)
    monkeypatch.setattr(injector, "load_manifest", lambda work=None: MANIFEST)
    return state


def _config(tmp_path: Path, repeats: int = 1) -> InjectorConfig:
    return InjectorConfig(
        "http://collector", "http://query", "postgresql://db", tmp_path / "out", repeats
    )


def test_runs_setup_baselines_then_faults_and_writes_ground_truth(
    fakes: dict[str, Any], tmp_path: Path
) -> None:
    lines: list[str] = []
    data = Injector(_catalog(), _config(tmp_path, repeats=2), lines.append).run()
    runs = [c[1:] for c in CALLS if c[0] == "run"]
    assert runs == [
        ("rag-qa", "ingest", "main", False),
        ("rag-qa", "warranty", "main", False),
        ("rag-qa", "warranty", "rag-commit", True),
        ("rag-qa", "warranty", "rag-commit", True),
        ("notes-pipeline", "launch-review", "main", False),
        ("notes-pipeline", "launch-review", "main", True),
        ("notes-pipeline", "launch-review", "main", True),
    ]
    assert ("prepare", "notes-pipeline", ["m"]) in CALLS and CALLS[-1] == (
        "mock-stop",
        "notes-pipeline",
    )
    assert data["summary"] == {
        "faults": 2, "runs": 4, "valid_runs": 4, "reproducible_faults": 2, "invalid_faults": [],
    }  # fmt: skip
    rag = data["runs"][0]
    assert rag["repo"] == {"ref": "fault/rag-commit", "head": "headsha", "fault_commit": "faultsha"}
    assert rag["culprits"][0]["commit"] == "faultsha" and rag["baseline_trace_id"] == "t1"
    assert rag["env"] == {"RAG_SERVICE_VERSION": "1.1.0"} and rag["observed"]["exit_code"] == 0
    notes = data["runs"][2]
    assert notes["repo"] == {"ref": "main", "head": "mainsha", "fault_commit": None}
    assert notes["env"] == {"NOTES_WEBHOOK_URL": "http://mock-notes-pipeline/stub/x"}
    assert data["setup"][0]["scenario"] == "ingest" and len(data["baselines"]) == 2
    written = json.loads((tmp_path / "out" / "ground_truth.json").read_text(encoding="utf-8"))
    assert written == data
    assert any("ok  [2] rag-commit" in line for line in lines)


def test_env_layers_run_env_fault_env_and_expands(fakes: dict[str, Any], tmp_path: Path) -> None:
    Injector(_catalog(), _config(tmp_path), lambda _: None).run()
    fault = ENVS["rag-qa/warranty/fault"]
    assert fault["DEPLOYMENT_ID"] == "d1" and fault["RAG_SERVICE_VERSION"] == "1.1.0"
    assert fault["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector"
    assert (
        fault["DATABASE_URL"] == "postgresql://db" and fault["MOCK_LLM_URL"] == "http://mock-rag-qa"
    )
    healthy = ENVS["notes-pipeline/launch-review/healthy"]
    assert healthy["N"] == "http://mock-notes-pipeline" and "NOTES_WEBHOOK_URL" not in healthy


def test_invalid_fault_runs_are_recorded(fakes: dict[str, Any], tmp_path: Path) -> None:
    fakes["bad_fault"] = True  # the culprit span is missing from the trace
    lines: list[str] = []
    data = Injector(_catalog(COMMIT_FAULT), _config(tmp_path), lines.append).run()
    assert data["summary"]["invalid_faults"] == ["rag-commit"]
    assert data["runs"][0]["problems"] == ["culprit span 'rag.retrieve' is not in the trace"]
    assert any(line.startswith("  BAD") for line in lines)


def test_a_failing_healthy_run_stops_the_injection(fakes: dict[str, Any], tmp_path: Path) -> None:
    fakes["bad_healthy"] = "warranty"
    with pytest.raises(InjectorError, match="healthy run rag-qa/warranty failed"):
        Injector(_catalog(), _config(tmp_path), lambda _: None).run()


def test_selection_and_preconditions(fakes: dict[str, Any], tmp_path: Path) -> None:
    data = Injector(_catalog(), _config(tmp_path), lambda _: None).run(["notes-env", "notes-env"])
    assert [r["fault_id"] for r in data["runs"]] == ["notes-env"]
    with pytest.raises(InjectorError, match="unknown fault id"):
        Injector(_catalog(), _config(tmp_path), lambda _: None).run(["nope"])
    with pytest.raises(InjectorError, match="repeats must be >= 1"):
        Injector(_catalog(), _config(tmp_path, repeats=0))
    other = {**COMMIT_FAULT, "id": "rag-unbuilt"}
    with pytest.raises(InjectorError, match="no branch for rag-unbuilt"):
        Injector(_catalog(other), _config(tmp_path), lambda _: None).run()


def test_cli_inject(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from rca_faults import cli

    seen: dict[str, Any] = {}
    summary = {
        "faults": 1,
        "runs": 2,
        "valid_runs": 2,
        "reproducible_faults": 1,
        "invalid_faults": [],
    }

    class FakeInjector:
        def __init__(self, catalog: Catalog, config: InjectorConfig) -> None:
            seen["config"] = config

        def run(self, fault_ids: Any) -> dict[str, Any]:
            seen["ids"] = fault_ids
            return {"summary": dict(summary)}

    monkeypatch.setattr(cli, "Injector", FakeInjector)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["inject"])
    assert "DATABASE_URL" in capsys.readouterr().err
    args = ["inject", "rag-min-score-raised", "--repeats", "2", "--out", str(tmp_path),
            "--database-url", "postgresql://db", "--query", "http://q"]  # fmt: skip
    cli.main(args)
    assert "1 faults, 2 runs: 2 valid" in capsys.readouterr().out
    config = seen["config"]
    assert (config.repeats, config.out_dir, config.query_url) == (2, tmp_path, "http://q")
    assert seen["ids"] == ["rag-min-score-raised"]
    summary["invalid_faults"] = ["rag-min-score-raised"]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 1 and "invalid: rag-min-score-raised" in capsys.readouterr().out


def test_unfinished_fault_runs_are_recorded_not_fatal(
    fakes: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = iter([None, None, TraceError("trace incomplete")])

    def fetch(query_url: str, trace_id: str, drained: bool = False) -> dict[str, Any]:
        error = next(calls)
        if error:
            raise error
        spans = [{"name": "rag.retrieve", "status_code": "unset", "start_ns": 0, "end_ns": 1}]
        return {"trace": {"root_span_id": "r"}, "spans": spans}

    monkeypatch.setattr("rca_faults.traces.fetch_trace", fetch)
    data = Injector(_catalog(COMMIT_FAULT), _config(tmp_path), lambda _: None).run()
    run = data["runs"][0]
    assert run["valid"] is False and run["observed"] is None
    assert run["problems"] == ["run not completed: trace incomplete"]
    assert run["trace_id"] is not None  # the app ran and printed its trace id


def test_waits_for_the_stream_when_redis_is_configured(
    fakes: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drains: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "rca_faults.traces.wait_for_drain", lambda url, stream: drains.append((url, stream))
    )
    dsn = "postgresql://u:secretpw@db/x"
    config = InjectorConfig(
        "http://c", "http://q", dsn, tmp_path / "out", redis_url="redis://r", stream="s"
    )
    data = Injector(_catalog(COMMIT_FAULT), config, lambda _: None).run()
    assert drains == [("redis://r", "s")] * 3  # setup, baseline, fault
    assert [c for c in CALLS if c[0] == "fetch"] == [("fetch", True)] * 3
    text = (tmp_path / "out" / "ground_truth.json").read_text(encoding="utf-8")
    assert "secretpw" not in text and data["summary"]["valid_runs"] == 1


def test_a_crash_still_writes_what_ran(
    fakes: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any) -> None:
        raise KeyboardInterrupt

    data_before = Injector(_catalog(COMMIT_FAULT, ENV_FAULT), _config(tmp_path), lambda _: None)
    monkeypatch.setattr(
        "rca_faults.apps.scenario_setup",
        lambda tree, app: boom() if app == "notes-pipeline" else ["ingest"],
    )
    with pytest.raises(KeyboardInterrupt):
        data_before.run()
    written = json.loads((tmp_path / "out" / "ground_truth.json").read_text(encoding="utf-8"))
    assert [r["fault_id"] for r in written["runs"]] == ["rag-commit"]
