import os
import sys
from pathlib import Path

import pytest

from rca_faults import apps
from rca_faults.apps import AppRunError


def test_expand() -> None:
    out = apps.expand({"A": "${URL}/x", "C": "$$"}, {"URL": "http://h"})
    assert out == {"A": "http://h/x", "C": "$"}
    with pytest.raises(AppRunError, match=r"B: unknown variable \$\{NOPE\}"):
        apps.expand({"B": "${NOPE}/y"}, {})
    with pytest.raises(AppRunError, match="bad placeholder"):
        apps.expand({"B": "50$"}, {})


def test_child_env_drops_inherited_app_settings() -> None:
    inherited = {
        "PATH": "p",
        "RAG_MIN_SCORE": "0.9",
        "TOOL_AGENT_MAX_STEPS": "1",
        "NOTES_NOTIFY": "false",
        "DEPLOYMENT_ID": "mine",
        "OTEL_SDK_DISABLED": "true",
        "MOCK_LLM_URL": "http://elsewhere",
        "PYTHONPATH": "x",
        "DATABASE_URL": "postgresql://prod",
        "RCA_GIT_SHA": "abc",
        "PGPASSWORD": "secret",
        "HTTPS_PROXY": "http://proxy",
        "http_proxy": "http://proxy",
        "OPENAI_API_KEY": "sk-x",
        "LANGSMITH_TRACING": "true",
        "PYTHONHASHSEED": "random",
    }
    base = {"MOCK_LLM_URL": "http://mock", "DATABASE_URL": "postgresql://bench"}
    env = apps.child_env(inherited, base, {"X": "${MOCK_LLM_URL}/stub", "DEPLOYMENT_ID": "d"})
    assert env == {
        "PATH": "p",
        "MOCK_LLM_URL": "http://mock",
        "DATABASE_URL": "postgresql://bench",
        "X": "http://mock/stub",
        "DEPLOYMENT_ID": "d",
        "NO_PROXY": "127.0.0.1,localhost",
        "PYTHONHASHSEED": "0",
    }


def test_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert apps.argv("rag-qa", tmp_path, "s") == [
        sys.executable, "-m", "rca_rag_qa.cli", "run", "--scenario", "s",
    ]  # fmt: skip
    monkeypatch.setattr("shutil.which", lambda _: "/bin/node")
    node = apps.argv("notes-pipeline", tmp_path, "s")
    assert node[0] == "/bin/node" and node[1].endswith("cli.ts") and node[-1] == "s"
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(AppRunError, match="node not found"):
        apps.argv("notes-pipeline", tmp_path, "s")
    with pytest.raises(AppRunError, match="unknown app"):
        apps.argv("nope", tmp_path, "s")


def _fake_app(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    """Make every app a tiny python script."""
    monkeypatch.setattr(
        apps, "argv", lambda app, checkout, scenario: [sys.executable, "-c", script]
    )


def test_run_scenario_parses_the_last_json_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_app(
        monkeypatch,
        "import json, os, sys; print('noise'); print('{\"partial\": 1}');"
        "print(json.dumps({'trace_id': 'ab' * 16, 'expectation_met': False,"
        " 'pp': os.environ.get('PYTHONPATH')}));"
        "print('oops', file=sys.stderr); sys.exit(1)",
    )
    result = apps.run_scenario("rag-qa", tmp_path, "s", {"SYSTEMROOT": "C:\\Windows"})
    assert (
        result.exit_code == 1
        and result.trace_id == "abababababababababababababababab"
        and result.expectation_met is False
    )
    assert result.output["pp"] == str(tmp_path / "apps" / "rag-qa" / "src")
    assert "oops" in result.stderr_tail and result.duration_s >= 0


def test_run_scenario_without_a_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_app(monkeypatch, "print('{not json'); import sys; sys.exit(2)")
    with pytest.raises(AppRunError, match="no JSON result with a trace_id"):
        apps.run_scenario("notes-pipeline", tmp_path, "s", dict(os.environ))
    _fake_app(monkeypatch, "print('{\"expectation_met\": true}')")
    with pytest.raises(AppRunError, match="no JSON result"):
        apps.run_scenario("rag-qa", tmp_path, "s", dict(os.environ))


def test_expectation_met_only_reports_booleans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_app(
        monkeypatch,
        'print(\'{"trace_id": "abababababababababababababababab", "expectation_met": "yes"}\')',
    )
    assert apps.run_scenario("rag-qa", tmp_path, "s", dict(os.environ)).expectation_met is None


def test_scenario_setup(tmp_path: Path) -> None:
    path = tmp_path / "apps" / "rag-qa" / "scenarios.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"setup": ["ingest"], "scenarios": []}', encoding="utf-8")
    assert apps.scenario_setup(tmp_path, "rag-qa") == ["ingest"]
    path.write_text('{"setup": "ingest"}', encoding="utf-8")
    with pytest.raises(AppRunError, match="setup must be a list"):
        apps.scenario_setup(tmp_path, "rag-qa")
    with pytest.raises(AppRunError, match="cannot read"):
        apps.scenario_setup(tmp_path, "tool-agent")


def test_run_scenario_rejects_an_invalid_trace_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_app(monkeypatch, 'print(\'{"trace_id": "not-hex"}\')')
    with pytest.raises(AppRunError, match="invalid trace_id 'not-hex'"):
        apps.run_scenario("rag-qa", tmp_path, "s", dict(os.environ))
