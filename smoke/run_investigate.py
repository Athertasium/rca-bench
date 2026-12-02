"""Manual check (4.6): real-LLM investigations of a few injected faults.

    uv run --env-file .env.local python smoke/run_investigate.py [FAULT ...] [--out DIR]

Throwaway DB + stream, real collector/worker/query; each fault is injected, then
`rca-agent investigate` + `rca-agent draft` run as a user would run them. Prints every
report next to its ground truth. Costs real LLM calls; nothing is posted anywhere.
LLM settings: LLM_PROVIDER / LLM_MODEL / ... (see rca_llm).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import redis
from run_apps import as_url
from run_smoke import REDIS_URL, ROOT, services, throwaway_db
from run_tools import _force_remove

FAULTS = (
    "rag-min-score-raised",
    "tool-fx-api-rate-limited",
    "notes-wrong-chat-model",
    "notes-due-column-renamed",
    "tool-prompt-discourages-tools",
)
AGENT = [sys.executable, "-m", "rca_agent.cli"]
FAULTS_CLI = [sys.executable, "-m", "rca_faults.cli"]
# settings of the LLM only: the agent process never sees fault or harness variables
LLM_ENV = ("LLM_", "ANTHROPIC_", "OPENROUTER_", "NVIDIA_")


def run(argv: list[str], env: dict[str, str], *, capture: bool = False) -> tuple[int, str]:
    proc = subprocess.run(  # noqa: S603 - fixed argv
        argv, env=env, cwd=ROOT, check=False, text=True, encoding="utf-8",
        stdout=subprocess.PIPE if capture else None,
    )  # fmt: skip
    return proc.returncode, (proc.stdout or "").strip()


def agent_env() -> dict[str, str]:
    drop = ("RCA_", "RAG_", "TOOL_AGENT_", "NOTES_", "DEPLOYMENT_", "MOCK_LLM_", "GITHUB_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    return {**env, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}


def show(truth: dict[str, Any], result: dict[str, Any]) -> None:
    print(f"\n=== {truth['fault_id']} ({truth['category']}, {truth['outcome']})")
    print(f"truth   : {truth['root_cause']}")
    print(f"culprits: {json.dumps(truth['culprits'])}")
    print(
        f"status  : {result['status']} steps={result['steps']} "
        f"attempts={result['report_attempts']} {result['duration_s']:.0f}s "
        f"${result['cost']['cost_usd']:.4f} "
        f"(unpriced calls: {result['cost']['unpriced_calls']}) "
        f"models={result['models']} error={result['error']}"
    )
    for problem in result["problems"]:
        print(f"problem : {problem}")
    report = result["report"]
    if report is None:
        return
    for hyp in report["top3"]:
        culprit = {k: v for k, v in hyp["culprit"].items() if v}
        print(f"  {hyp['confidence']:.2f} {hyp['category']}: {hyp['statement']}\n       {culprit}")
    print(f"cause   : {report['root_cause']}")
    print(f"fix     : {report['suggested_fix']}")


def investigate(
    truth: dict[str, Any],
    query_url: str,
    env: dict[str, str],
    llm_env: dict[str, str],
    out: Path,
) -> None:
    ref = [truth["fault_id"]] if truth["repo"]["fault_commit"] else []
    code, checkout = run([*FAULTS_CLI, "fixture", "checkout", *ref], env, capture=True)
    if code:
        print(f"{truth['fault_id']}: checkout failed", file=sys.stderr)
        return
    path = out / f"{truth['fault_id']}.json"
    query = ["--query-url", query_url]
    code, _ = run(
        [*AGENT, "investigate", truth["trace_id"], "--repo", checkout, *query,
         "--max-output-tokens", "8192", "--out", str(path)],
        llm_env,
    )  # fmt: skip
    if not path.exists():
        print(f"{truth['fault_id']}: investigation exited {code}", file=sys.stderr)
        return
    if code == 0:
        run([*AGENT, "draft", str(path), *query, "--force"], env)
    show(truth, json.loads(path.read_text(encoding="utf-8")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("faults", nargs="*", default=list(FAULTS))
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--out", type=Path, default=ROOT / f"bench/results/raw/manual-{stamp}")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    stream = f"rca:manual:{uuid.uuid4().hex[:8]}"
    fixture = Path(tempfile.mkdtemp(prefix="rca-fixture-"))
    llm_env = agent_env()
    for name in [n for n in os.environ if n.startswith(LLM_ENV)]:
        del os.environ[name]  # keys reach the investigating agent only, not the services
    env = {
        **os.environ,
        "RCA_FIXTURE_DIR": str(fixture),
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
    }
    rds = redis.Redis.from_url(REDIS_URL)
    try:
        with throwaway_db() as dsn, services(dsn, stream, out) as svc:
            inject = ["inject", *args.faults, "--out", str(out), "--collector",
                      svc.collector_url, "--query", svc.query_url, "--database-url", as_url(dsn),
                      "--redis-url", REDIS_URL, "--stream", stream]  # fmt: skip
            for step in (["fixture", "build"], inject):
                code, _ = run([*FAULTS_CLI, *step], env)
                if code:
                    print(f"{step[0]} failed", file=sys.stderr)
                    return 1
            truths = json.loads((out / "ground_truth.json").read_text(encoding="utf-8"))["runs"]
            for truth in truths:
                investigate(truth, svc.query_url, env, llm_env, out)
                sys.stdout.flush()
    finally:
        rds.delete(stream, f"{stream}:dead")
        rds.close()
        shutil.rmtree(fixture, onexc=_force_remove)
    print(f"\nresults: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
