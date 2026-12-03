from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from rca_bench import config
from rca_bench.errors import BenchError
from rca_faults.catalog import load_catalog
from rca_llm import LLMSettings

AGENT = config.agent_config(
    LLMSettings(provider="fake", model="m"),
    model=None,
    max_steps=20,
    max_tokens=1000,
    max_output_tokens=100,
    temperature=None,
)


def test_model_defaults_to_settings_and_can_be_overridden() -> None:
    assert AGENT.model == "m"
    other = config.agent_config(
        LLMSettings(provider="fake", model="m"),
        model="x",
        max_steps=1,
        max_tokens=1,
        max_output_tokens=1,
        temperature=0.0,
    )
    assert other.model == "x"


def test_select_faults() -> None:
    catalog = load_catalog()
    every = [f.id for f in catalog.faults]
    assert config.select_faults(catalog, ["all"], []) == every
    assert config.select_faults(catalog, [], []) == every
    rag = config.select_faults(catalog, ["rag-qa"], [])
    assert rag and all(catalog.by_id()[i].app == "rag-qa" for i in rag)
    assert config.select_faults(catalog, ["all"], [every[3], every[1]]) == [every[1], every[3]]


@pytest.mark.parametrize(
    ("apps", "faults", "message"),
    [
        (["nope"], [], "unknown app"),
        (["all"], ["nope"], "unknown fault"),
        (["rag-qa"], ["notes-webhook-outage"], "no fault matches"),
    ],
)
def test_select_faults_rejects(apps: list[str], faults: list[str], message: str) -> None:
    with pytest.raises(BenchError, match=message):
        config.select_faults(load_catalog(), apps, faults)


def test_run_round_trip(tmp_path: Path) -> None:
    run = config.new_run(["a", "b"], 3, AGENT)
    assert config.load_run(tmp_path) is None
    config.save_run(tmp_path, run)
    assert config.load_run(tmp_path) == run
    assert run.database == f"rca_bench_{run.run_id}"
    with pytest.raises(BenchError):
        config.new_run(["a"], 0, AGENT)


@pytest.mark.parametrize("change", [{"run_id": "x; DROP"}, {"version": 2}, {"agent": {}}])
def test_bad_run_file(tmp_path: Path, change: dict[str, object]) -> None:
    config.save_run(tmp_path, config.new_run(["a"], 1, AGENT))
    path = tmp_path / config.RUN_FILE
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(BenchError):
        config.load_run(tmp_path)


def test_resume_needs_the_same_settings() -> None:
    run = config.new_run(["a", "b"], 2, AGENT)
    config.check_resumable(run, ["b", "a"], 2, AGENT)
    with pytest.raises(BenchError, match="model: 'm' -> 'n'"):
        config.check_resumable(run, ["a", "b"], 2, replace(AGENT, model="n"))
    with pytest.raises(BenchError, match="code_sha256"):
        config.check_resumable(run, ["a", "b"], 2, replace(AGENT, code_sha256="0"))
    with pytest.raises(BenchError, match="faults; repeats: 2 -> 3"):
        config.check_resumable(run, ["a"], 3, AGENT)


def test_source_hash_ignores_line_endings_only(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "ignored.pyc").write_bytes(b"1")
    before = config.source_hash([tmp_path])
    (tmp_path / "a.py").write_bytes(b"x = 1\r\n")
    assert config.source_hash([tmp_path]) == before
    (tmp_path / "a.py").write_bytes(b"x = 2\n")
    assert config.source_hash([tmp_path]) != before
