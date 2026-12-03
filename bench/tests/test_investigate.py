from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from rca_bench import investigate, stack
from rca_bench.config import AgentConfig
from rca_bench.errors import BenchError

AGENT = AgentConfig(
    provider="fake", model="m", fallbacks=("a", "b"), timeout_s=5.0, max_attempts=2,
    total_timeout_s=9.0, max_steps=20, max_tokens=1000, max_output_tokens=100,
    temperature=None, code_sha256="0",
)  # fmt: skip
JOB = investigate.Job("ab" * 16, "http://127.0.0.1:1", Path("repo"))


def test_environments_do_not_mix() -> None:
    env = {
        "PATH": "p", "DATABASE_URL": "d", "REDIS_URL": "r", "RCA_FIXTURE_DIR": "f",
        "RAG_TOP_K": "1", "ANTHROPIC_API_KEY": "k", "NVIDIA_KIMI_API_KEY": "n",
        "OPENROUTER_KEY": "o", "LLM_MODEL": "m", "GITHUB_TOKEN": "t",
    }  # fmt: skip
    agent, service = stack.agent_env(env), stack.service_env(env)
    keys = {"ANTHROPIC_API_KEY", "NVIDIA_KIMI_API_KEY", "OPENROUTER_KEY", "LLM_MODEL"}
    always = {"PATH", "PYTHONUNBUFFERED", "PYTHONUTF8"}
    assert set(agent) == keys | always
    assert set(service) == always | {"DATABASE_URL", "REDIS_URL", "RCA_FIXTURE_DIR", "RAG_TOP_K"}


def test_frozen_llm_settings_win() -> None:
    env = investigate.llm_env(AGENT, {"LLM_MODEL": "other", "KEY": "k"})
    assert (env["LLM_MODEL"], env["LLM_FALLBACKS"], env["KEY"]) == ("m", "a,b", "k")


def test_argv(tmp_path: Path) -> None:
    command = investigate.argv(AGENT, JOB, tmp_path / "r.json")
    assert command[3:5] == ["investigate", "ab" * 16]
    assert "--temperature" not in command
    warm = investigate.argv(replace(AGENT, temperature=0.0), JOB, tmp_path / "r.json")
    assert warm[-2:] == ["--temperature", "0.0"]


def test_real_agent_that_cannot_start_is_a_problem(tmp_path: Path) -> None:
    env = stack.agent_env(dict(os.environ))
    job = investigate.Job("ab" * 16, f"http://127.0.0.1:{stack.free_port()}", tmp_path)
    problem = investigate.agent_process(AGENT, env)(job, tmp_path / "r.json")
    assert problem is not None and "exited with 2" in problem and "setup failed" in problem


def test_hung_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*args: Any, **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired("agent", 1)

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(investigate.AgentTimeoutError, match="did not finish"):
        investigate.agent_process(AGENT, {})(JOB, tmp_path / "r.json")


def test_process_that_dies_is_reported(tmp_path: Path) -> None:
    env = stack.service_env(dict(os.environ))
    url = f"http://127.0.0.1:{stack.free_port()}"
    with (
        pytest.raises(BenchError, match="exited with"),
        stack.process("rca_no_such_module", env, tmp_path / "x.log", url),
    ):
        pass
    assert b"No module named" in (tmp_path / "x.log").read_bytes()
