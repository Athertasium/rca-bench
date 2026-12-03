"""One investigation = one `rca-agent investigate` process.

A process per investigation keeps the agent away from the harness: it gets a trace id, a
query API url, a clone of the service and the LLM settings, nothing else.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from rca_bench.config import AgentConfig

TIMEOUT_S = 4500  # 20 steps of 180 s, plus tools


@dataclass(frozen=True)
class Job:
    """What an investigation may know; carries no fault id or ground truth."""

    trace_id: str
    query_url: str
    repo: Path


class AgentTimeoutError(Exception):
    """The agent was killed: it took too long (counts as a try, see `results`)."""


# writes the agent's result JSON to the path; returns None, or why there is no result
Investigate = Callable[[Job, Path], str | None]


def llm_env(agent: AgentConfig, env: Mapping[str, str]) -> dict[str, str]:
    """The frozen LLM settings, whatever the environment says by now."""
    return {
        **env,
        "LLM_PROVIDER": agent.provider,
        "LLM_MODEL": agent.model,
        "LLM_FALLBACKS": ",".join(agent.fallbacks),
        "LLM_TIMEOUT_S": str(agent.timeout_s),
        "LLM_MAX_ATTEMPTS": str(agent.max_attempts),
        "LLM_TOTAL_TIMEOUT_S": str(agent.total_timeout_s),
    }


def argv(agent: AgentConfig, job: Job, out: Path) -> list[str]:
    command = [
        *(sys.executable, "-m", "rca_agent.cli", "investigate", job.trace_id),
        *("--repo", str(job.repo), "--query-url", job.query_url, "--model", agent.model),
        *("--max-steps", str(agent.max_steps), "--max-tokens", str(agent.max_tokens)),
        *("--max-output-tokens", str(agent.max_output_tokens), "--out", str(out)),
    ]
    if agent.temperature is not None:
        command += ["--temperature", str(agent.temperature)]
    return command


def agent_process(agent: AgentConfig, env: Mapping[str, str]) -> Investigate:
    full = llm_env(agent, env)

    def investigate(job: Job, out: Path) -> str | None:
        try:
            proc = subprocess.run(  # noqa: S603 - fixed argv
                argv(agent, job, out), env=full, cwd=out.parent, check=False,
                timeout=TIMEOUT_S, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            raise AgentTimeoutError(f"the agent did not finish in {TIMEOUT_S} s") from None
        if not out.exists():
            return f"the agent exited with {proc.returncode}: {proc.stderr.strip()[-500:]}"
        return None

    return investigate
