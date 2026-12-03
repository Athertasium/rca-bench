"""The benchmark harness end to end (step 5.1 done-when); no real LLM calls.

    uv run python smoke/run_bench.py

Real Postgres/Redis/collector/worker/query/mock-llm and real fault injection:
  1. 3 faults x 2 repeats with a scripted agent whose "quota" runs out -> paused;
     resumed with a working one -> complete, without injecting again
  2. what the agent can see: only the app's healthy traces and the investigated one
  3. `rca-bench run` with the real `rca-agent` process and an unreachable LLM:
     the investigation is an llm_error -> exit 3, set aside for a retry
Needs `docker compose up -d` and `npm ci --prefix apps/notes-pipeline`.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from run_smoke import ROOT, SmokeError, check, get_json

from rca_agent.cli import pinned_repo
from rca_agent.context import load_trace_context
from rca_agent.loop import Investigator, dumps
from rca_agent.tools import build_toolbox
from rca_agent.tools.traces import QueryClient
from rca_bench import baselines, cli, config, results, runner, scoring, stack, stores
from rca_bench.investigate import Job
from rca_faults.catalog import load_catalog
from rca_llm import (
    FakeProvider,
    LLMClient,
    LLMSettings,
    PermanentError,
    PriceTable,
    ProviderResponse,
    ToolUseBlock,
    Usage,
)

FAULTS = ["rag-min-score-raised", "tool-fx-api-rate-limited", "notes-webhook-outage"]
MODEL = "claude-haiku-5-5"
CLI = [sys.executable, "-m", "rca_bench.cli"]


class ScriptedAgent:
    """deploy_meta, then a report citing the root span. Out of quota after `quota` runs."""

    def __init__(self, quota: int) -> None:
        self.quota = quota
        self.jobs: list[Job] = []
        self.visible: list[set[str]] = []

    def __call__(self, job: Job, out: Path) -> str | None:
        self.jobs.append(job)
        listed = get_json(f"{job.query_url}/api/v1/traces?limit=200")["items"]
        self.visible.append({t["trace_id"] for t in listed})
        query = QueryClient(job.query_url)
        context = load_trace_context(query, job.trace_id)
        repo, ref = pinned_repo(job.repo, context.revision, None)
        check(ref == context.revision, f"repo pinned to {ref}")
        script: list[ProviderResponse | Exception] = [PermanentError("out of quota")]
        if len(self.jobs) <= self.quota:
            script = self._script(context.root_span_id or "")
        client = LLMClient(FakeProvider(script), PriceTable.default())
        toolbox = build_toolbox(query, context.trace_id, repo)
        result = asyncio.run(Investigator(client, MODEL, toolbox, context).run())
        out.write_text(dumps(result), encoding="utf-8")
        return None

    @staticmethod
    def _script(root: str) -> list[ProviderResponse | Exception]:
        report = {
            "root_cause": "scripted",
            "top3": [{"category": "other", "statement": "scripted", "span_ids": [root],
                      "culprit": {"span_id": root}, "confidence": 0.5}],
            "evidence": [{"claim": "scripted", "span_ids": [root]}],
            "suggested_fix": "none",
        }  # fmt: skip
        usage = Usage(input_tokens=1000, output_tokens=100)
        calls = [ToolUseBlock("d", "deploy_meta", {}), ToolUseBlock("r", "submit_report", report)]
        return [ProviderResponse(MODEL, (call,), "tool_use", usage) for call in calls]


def check_isolation(agent: ScriptedAgent, truth: dict[str, Any]) -> None:
    by_trace = {r["trace_id"]: r for r in truth["runs"]}
    for job, visible in zip(agent.jobs, agent.visible, strict=True):
        run = by_trace[job.trace_id]
        expected = {*runner.healthy_traces(truth, run["app"]), job.trace_id}
        check(visible == expected, f"{run['fault_id']}: sees {visible ^ expected} too much/little")
        text = f"{job.repo}".lower()
        check(run["fault_id"] not in text and "fault" not in text, f"path leaks: {text}")


def single_call_client() -> LLMClient:
    usage = Usage(input_tokens=1000, output_tokens=100)
    call = ToolUseBlock("r", "submit_report", {"root_cause": "not a valid report"})
    script = [ProviderResponse(MODEL, (call,), "tool_use", usage)]
    return LLMClient(FakeProvider(script), PriceTable.default())


def run_baselines(out: Path, infra: runner.Infra) -> None:
    """The heuristic finds what errors show and nothing silent; one call has no repair."""
    env = {**os.environ, "DATABASE_URL": infra.admin_url}
    command = [*CLI, "baseline", str(out), baselines.HEURISTIC]
    code = subprocess.run(command, env=env, cwd=ROOT, check=False).returncode  # noqa: S603
    check(code == 0, f"rca-bench baseline exited {code}")
    run = config.load_run(out)
    assert run is not None  # noqa: S101
    home = baselines.freeze(out, run, baselines.SINGLE_CALL)
    method = baselines.single_call(run.agent, single_call_client)
    outcome = runner.execute_baseline(run, out, home, infra, method, runner.Limits())
    check(outcome == "complete", f"single-call: {outcome}")
    rows = json.loads((home / results.INDEX).read_text(encoding="utf-8"))
    check([r["status"] for r in rows] == ["invalid_report"] * 6, f"single-call: {rows}")


def check_baseline_scores(out: Path) -> None:
    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    check(comparison["investigations"] == 6, "comparison")
    check(set(comparison["methods"]) == {"agent", *baselines.NAMES}, "methods")
    home = baselines.directory(out, baselines.HEURISTIC)
    score = json.loads((home / scoring.SCORE).read_text(encoding="utf-8"))
    top1 = {fault: s["top1"] for fault, s in score["per_fault"].items()}
    check(top1["rag-min-score-raised"] == 0, f"heuristic found a silent fault: {top1}")
    check(top1["tool-fx-api-rate-limited"] == 2, f"heuristic missed a plain 429: {top1}")


def check_score(out: Path, infra: runner.Infra) -> None:
    """The scripted reports blame the root span: all misses, every citation real."""
    env = {**os.environ, "DATABASE_URL": infra.admin_url}
    code = subprocess.run([*CLI, "score", str(out)], env=env, cwd=ROOT, check=False).returncode  # noqa: S603
    check(code == 0, f"rca-bench score exited {code}")
    score = json.loads((out / scoring.SCORE).read_text(encoding="utf-8"))
    check(score["complete"] and score["overall"]["n"] == 6, f"scored: {score['overall']}")
    check(score["overall"]["top3"] == 0, "a scripted report was scored as right")
    cited = score["citations"]
    check(cited["fully_valid_reports"] == 6 and cited["cited"] == 6, f"citations: {cited}")
    check(score["cost_usd"]["unknown"] == 0 and score["cost_usd"]["mean"] > 0, "cost missing")


def scripted(out: Path, infra: runner.Infra) -> None:
    agent_cfg = config.agent_config(
        LLMSettings(provider="fake", model=MODEL), model=None, max_steps=20,
        max_tokens=400_000, max_output_tokens=4096, temperature=None,
    )  # fmt: skip
    run = config.new_run(FAULTS, 2, agent_cfg)
    config.save_run(out, run)
    catalog = load_catalog()
    try:
        short = ScriptedAgent(quota=2)
        limits = runner.Limits(max_llm_errors=2)
        outcome = runner.execute(run, out, catalog, infra, short, limits)
        check(outcome == "paused", f"first pass: {outcome}")
        truth = runner.load_truth(out)
        check(all(r["valid"] for r in truth["runs"]), f"invalid runs: {truth['summary']}")
        enough = ScriptedAgent(quota=99)
        outcome = runner.execute(run, out, catalog, infra, enough, limits)
        check(outcome == "complete", f"resumed: {outcome}")
        check(runner.load_truth(out) == truth, "injected again")
        check((len(short.jobs), len(enough.jobs)) == (4, 4), "investigation counts")
        check_isolation(short, truth)
        check_isolation(enough, truth)
        rows = json.loads((out / results.INDEX).read_text(encoding="utf-8"))
        check([r["status"] for r in rows] == ["reported"] * 6, f"index: {rows}")
        check(sum(r["failed_tries"] for r in rows) == 2, "failed tries")
        check(all(r["cost"]["cost_usd"] > 0 for r in rows), "cost missing")
        check(not stores.exists(infra.admin_url, f"{run.database}_view"), "view left behind")
        print(f"  ok  {cli.summary(out)}")
        run_baselines(out, infra)
        check_score(out, infra)
        check_baseline_scores(out)
    finally:
        runner.clean(run, infra.admin_url)
    check(not stores.exists(infra.admin_url, run.database), "database left behind")


def real_process(out: Path, env: dict[str, str]) -> None:
    argv = [*CLI, "run", "--faults", FAULTS[0], "--repeats", "1", "--out", str(out)]
    argv += ["--max-llm-errors", "1"]
    code = subprocess.run(argv, env=env, cwd=ROOT, check=False).returncode  # noqa: S603
    try:
        check(code == cli.EXIT_PAUSED, f"rca-bench run exited {code}")
        failed = list((out / results.REPORTS).rglob("*.failed-1.json"))
        check(len(failed) == 1, f"failed results: {failed}")
        result = json.loads(failed[0].read_text(encoding="utf-8"))
        check(result["status"] == "llm_error", f"status {result['status']}")
        check(result["tool_calls"][0]["is_error"] is False, "the agent could not read the trace")
        print(f"  ok  real agent process: {result['status']} ({result['error']})")
    finally:
        subprocess.run([*CLI, "clean", str(out)], env=env, cwd=ROOT, check=True)  # noqa: S603


def main() -> int:
    logs = Path(tempfile.mkdtemp(prefix="rca-bench-smoke-"))
    infra = runner.Infra(
        os.environ.get("DATABASE_URL") or cli.DEFAULT_DATABASE_URL,
        os.environ.get("REDIS_URL") or cli.DEFAULT_REDIS_URL,
        stack.service_env(os.environ),
    )
    # an LLM endpoint nobody listens on: the call fails without leaving this machine
    env = {
        **os.environ,
        "LLM_PROVIDER": "anthropic",
        "LLM_MODEL": MODEL,
        "LLM_MAX_ATTEMPTS": "1",
        "ANTHROPIC_API_KEY": "unused",
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{stack.free_port()}",
    }
    try:
        scripted(logs / "scripted", infra)
        real_process(logs / "process", env)
    except SmokeError as err:
        print(f"BENCH SMOKE FAILED: {err}\n  {logs}", file=sys.stderr)
        return 1
    shutil.rmtree(logs)
    print("BENCH SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
