"""smoke/repro.py: the one-command reproduction, with the commands faked."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("repro", ROOT / "smoke" / "repro.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["repro"] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


repro = _load()
HEALTHY = "postgres healthy\nredis healthy\n"
UP = ["/bin/docker", "compose", "up", "-d", "--wait", "postgres", "redis"]


class Shell:
    """Records commands; exit codes by first matching word, outputs by program."""

    def __init__(self, codes: dict[str, int] | None = None, ps: str = HEALTHY) -> None:
        self.codes = codes or {}
        self.ps = ps
        self.calls: list[list[str]] = []
        self.said: list[str] = []

    def call(self, argv: Sequence[str]) -> int:
        self.calls.append(list(argv))
        return next((c for word, c in self.codes.items() if word in argv), 0)

    def output(self, argv: Sequence[str]) -> str:
        self.calls.append(list(argv))
        return "v24.1.0\n" if argv[0].endswith("node") else self.ps

    def bench(self) -> list[list[str]]:
        return [c[3:] for c in self.calls if c[1:3] == ["-m", "rca_bench.cli"]]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(repro.shutil, "which", lambda name: f"/bin/{name}")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / ".package-lock.json").write_text("{}")
    monkeypatch.setattr(repro, "NOTES", tmp_path)
    monkeypatch.setattr(repro, "RESULTS", tmp_path / "results")


def options(tmp_path: Path, argv: Sequence[str] = ("--name", "r")) -> Any:
    return repro.parse(["--out", str(tmp_path / "out"), *argv], lambda: ("a", "b"))


def run(shell: Shell, opts: Any) -> int:
    code: int = repro.reproduce(opts, shell.call, shell.output, shell.said.append)
    return code


def test_full_pipeline_in_order(tmp_path: Path) -> None:
    shell = Shell()
    argv = ["--name", "r", "--batch", "5", "--price-as", "paid", "--repeats", "2"]
    assert run(shell, options(tmp_path, argv)) == 0
    out = str((tmp_path / "out").resolve())
    assert shell.bench() == [
        ["run", "--faults", "a,b", "--repeats", "2", "--out", out, "--batch", "5"],
        ["baseline", out, "heuristic"],  # no LLM: never paused by --batch
        ["baseline", out, "single-call", "--batch", "5"],
        ["score", out, "--price-as", "paid"],
        ["publish", out, "r"],
    ]
    assert UP not in shell.calls
    assert shell.calls[0] == ["/bin/node", "--version"]  # checked before anything starts
    assert shell.said[-1] == "published bench/results/r.md"


def test_defaults_and_options(tmp_path: Path) -> None:
    opts = options(tmp_path, ["--faults", " x, ,y ", "--skip-single-call"])
    assert opts.faults == ("x", "y") and opts.repeats == 1 and opts.batch is None
    plan = [label for label, _ in repro.steps(opts)]
    assert plan == ["agent", "heuristic", "score", "publish"]
    assert options(tmp_path, []).faults == ("a", "b")
    with pytest.raises(SystemExit):
        options(tmp_path, ["--repeats", "0"])


def test_name_is_fixed_by_the_first_call(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert repro.resolve_name(out, None, "2026-12-04") == "2026-12-04"
    assert repro.resolve_name(out, None, "2026-12-05") == "2026-12-04"  # resumed next day
    assert repro.resolve_name(out, "2026-12-04", "2026-12-05") == "2026-12-04"
    with pytest.raises(repro.ReproError, match="publishes as '2026-12-04'"):
        repro.resolve_name(out, "other", "2026-12-05")
    assert repro.resolve_name(tmp_path / "new", "mine", "2026-12-05") == "mine"
    assert json.loads((tmp_path / "new" / repro.STATE).read_text()) == {"name": "mine"}


def test_does_not_overwrite_another_runs_results(tmp_path: Path) -> None:
    opts = options(tmp_path)
    (opts.out / "run.json").write_text(json.dumps({"run_id": "ours"}))
    results = tmp_path / "results"
    results.mkdir()
    (results / "r.json").write_text(json.dumps({"run": {"run_id": "theirs"}}))
    shell = Shell()
    with pytest.raises(repro.ReproError, match="holds run theirs, not ours"):
        run(shell, opts)
    assert shell.bench()[-1][0] == "score"  # publish never started
    (results / "r.json").write_text(json.dumps({"run": {"run_id": "ours"}}))
    assert run(Shell(), opts) == 0  # republishing the same run is fine


@pytest.mark.parametrize(("step", "done"), [("run", 1), ("heuristic", 2), ("single-call", 3)])
def test_pause_stops_and_says_so(tmp_path: Path, step: str, done: int) -> None:
    shell = Shell({step: 3})
    assert run(shell, options(tmp_path)) == repro.EXIT_PAUSED
    assert len(shell.bench()) == done
    assert shell.said[-1].startswith("paused at ")


def test_failures_raise(tmp_path: Path) -> None:
    with pytest.raises(repro.ReproError, match="score failed") as err:
        run(Shell({"score": 2}), options(tmp_path))
    assert "another --out" not in str(err.value)
    with pytest.raises(repro.ReproError, match=r"agent failed .*use another --out"):
        run(Shell({"run": 2}), options(tmp_path))


def test_starts_services_and_installs_node_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    half = tmp_path / "half"
    (half / "node_modules" / "@opentelemetry").mkdir(parents=True)  # npm ci never finished
    monkeypatch.setattr(repro, "NOTES", half)
    shell = Shell(ps="postgres healthy\nredis starting\n")
    assert run(shell, options(tmp_path)) == 0
    assert UP in shell.calls
    assert ["/bin/npm", "ci", "--prefix", str(half)] in shell.calls


def test_setup_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(repro.ReproError, match="docker compose up"):
        run(Shell({"up": 1}, ps=""), options(tmp_path))
    monkeypatch.setattr(repro, "NOTES", tmp_path / "empty")
    with pytest.raises(repro.ReproError, match="npm ci"):
        run(Shell({"ci": 1}), options(tmp_path))
    monkeypatch.setattr(repro.shutil, "which", lambda name: None if name == "docker" else name)
    with pytest.raises(repro.ReproError, match="docker is not on PATH"):
        run(Shell(), options(tmp_path))


def test_node_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    assert repro.node_version("v22.18.0\n") == (22, 18)
    with pytest.raises(repro.ReproError, match=r"Node 22\.17"):
        repro.check_node(lambda argv: "v22.17.1")
    with pytest.raises(repro.ReproError, match="cannot read"):
        repro.node_version("node?")
    monkeypatch.setattr(repro.shutil, "which", lambda name: None)
    with pytest.raises(repro.ReproError, match="node is not on PATH"):
        repro.check_node(lambda argv: "v24.0.0")


def test_services_healthy() -> None:
    assert repro.services_healthy(HEALTHY + "jaeger \n")
    assert not repro.services_healthy("postgres healthy\n")
    assert not repro.services_healthy("")


def test_held_out_faults_are_the_published_ones() -> None:
    """Resuming refuses another fault list, so the default must stay the published one."""
    published = json.loads((ROOT / "bench" / "results" / "2026-12-04.json").read_text("utf-8"))
    assert repro.held_out_faults() == tuple(f["fault_id"] for f in published["per_fault"])


def test_main_reports_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_: object) -> int:
        raise repro.ReproError("boom")

    def interrupt(*_: object) -> int:
        raise KeyboardInterrupt

    argv = ["--faults", "a", "--out", str(tmp_path / "o")]
    monkeypatch.setattr(repro, "reproduce", fail)
    assert repro.main(argv) == 2
    assert "repro: boom" in capsys.readouterr().err
    monkeypatch.setattr(repro, "reproduce", interrupt)
    assert repro.main(argv) == 130
