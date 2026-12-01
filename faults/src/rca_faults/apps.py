"""Run a target app's `run --scenario ID` from a fixture checkout and parse its output.

Python apps run with the workspace interpreter and `PYTHONPATH=<checkout>/apps/<app>/src`
(it shadows the editable install), notes-pipeline with `node <checkout>/.../cli.ts`.
The child environment is built from scratch for every run: inherited settings with an
app prefix (RAG_*, TOOL_AGENT_*, NOTES_*, DEPLOYMENT_*, ...) are dropped so a developer's
shell cannot leak into a benchmark run; so are database (PG*), LLM API key and proxy
settings (a proxy would also intercept the local mock traffic).
"""

from __future__ import annotations

import json
import re
import shutil
import string
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PYTHON_MODULES = {"rag-qa": "rca_rag_qa.cli", "tool-agent": "rca_tool_agent.cli"}
NODE_APP = "notes-pipeline"
APP_NAMES = (*PYTHON_MODULES, NODE_APP)
_DROPPED_PREFIXES = (
    *("RAG_", "TOOL_AGENT_", "NOTES_", "DEPLOYMENT_", "MOCK_LLM_", "OTEL_"),
    *("PG", "OPENAI_", "ANTHROPIC_", "LANGCHAIN_", "LANGSMITH_"),
)
_DROPPED = frozenset(
    {"PYTHONPATH", "PYTHONHASHSEED", "RCA_GIT_SHA", "DATABASE_URL", "NODE_OPTIONS"}
    | {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}
)
_FIXED = {"NO_PROXY": "127.0.0.1,localhost", "PYTHONHASHSEED": "0"}
_TRACE_ID = re.compile(r"[0-9a-f]{32}")
RUN_TIMEOUT_S = 300


class AppRunError(RuntimeError):
    """The app could not be run, or printed no result (not: the app reported a failure)."""


@dataclass(frozen=True)
class RunResult:
    app: str
    scenario: str
    exit_code: int
    duration_s: float
    output: dict[str, Any]  # the command's JSON (trace_id, expectation_met, ...)
    stderr_tail: str

    @property
    def trace_id(self) -> str:
        return str(self.output["trace_id"])

    @property
    def expectation_met(self) -> bool | None:
        met = self.output.get("expectation_met")
        return met if isinstance(met, bool) else None


def expand(values: Mapping[str, str], context: Mapping[str, str]) -> dict[str, str]:
    """`${VAR}` in each value replaced from `context` (`$$` is a literal `$`)."""
    out = {}
    for key, value in values.items():
        try:
            out[key] = string.Template(value).substitute(context)
        except KeyError as err:
            raise AppRunError(f"{key}: unknown variable ${{{err.args[0]}}} in {value!r}") from err
        except ValueError as err:
            raise AppRunError(f"{key}: bad placeholder in {value!r} (use $$ for $)") from err
    return out


def child_env(
    inherited: Mapping[str, str], base: Mapping[str, str], overrides: Mapping[str, str]
) -> dict[str, str]:
    """inherited (minus app settings) + base, then `overrides` with ${VAR} expanded."""
    env = {
        k: v
        for k, v in inherited.items()
        if k.upper() not in _DROPPED and not k.upper().startswith(_DROPPED_PREFIXES)
    }
    env |= _FIXED | dict(base)
    return env | expand(overrides, env)


def argv(app: str, checkout: Path, scenario: str) -> list[str]:
    tail = ["run", "--scenario", scenario]
    if app in PYTHON_MODULES:
        return [sys.executable, "-m", PYTHON_MODULES[app], *tail]
    if app == NODE_APP:
        node = shutil.which("node")
        if node is None:
            raise AppRunError("node not found on PATH (notes-pipeline needs Node >= 22.18)")
        return [node, str(checkout / "apps" / NODE_APP / "src" / "cli.ts"), *tail]
    raise AppRunError(f"unknown app {app!r}")


def run_scenario(app: str, checkout: Path, scenario: str, env: Mapping[str, str]) -> RunResult:
    """Run one scenario from `checkout`; its exit code is reported, never raised."""
    env = dict(env)
    if app in PYTHON_MODULES:
        env["PYTHONPATH"] = str(checkout / "apps" / app / "src")
    started = time.monotonic()
    try:
        proc = subprocess.run(  # noqa: S603 - argv list, no shell
            argv(app, checkout, scenario),
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=RUN_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as err:
        raise AppRunError(f"{app}/{scenario}: {err}") from err
    duration = round(time.monotonic() - started, 3)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    try:
        output = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        output = None
    trace_id = output.get("trace_id") if isinstance(output, dict) else None
    if not isinstance(output, dict) or not isinstance(trace_id, str):
        raise AppRunError(
            f"{app}/{scenario} printed no JSON result with a trace_id "
            f"(exit {proc.returncode}):\n{proc.stderr[-2000:]}"
        )
    if not _TRACE_ID.fullmatch(trace_id):
        raise AppRunError(f"{app}/{scenario} printed an invalid trace_id {trace_id!r}")
    return RunResult(app, scenario, proc.returncode, duration, output, proc.stderr[-2000:])


def scenario_setup(checkout: Path, app: str) -> list[str]:
    """The app's setup scenario ids, in order (from the checkout's scenarios.json)."""
    path = checkout / "apps" / app / "scenarios.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        setup = data.get("setup", [])
    except (OSError, ValueError, AttributeError) as err:
        raise AppRunError(f"cannot read {path}: {err}") from err
    if not isinstance(setup, list) or not all(isinstance(s, str) for s in setup):
        raise AppRunError(f"{path}: setup must be a list of scenario ids")
    return setup
