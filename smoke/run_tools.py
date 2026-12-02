"""The agent's tools and loop on a real injected fault (steps 4.2 / 4.3 done-when).

    uv run python smoke/run_tools.py

Throwaway stack (DB, stream, collector/worker/query), fixture built outside the repo,
`rca-faults inject rag-min-score-raised`, then every agent tool against the real query
API and the fault's standalone checkout. Checks that the evidence an investigator needs
is reachable: the empty retrieval, the warning log, the revision change since the
baseline, and git blame / recent_commits / show_commit pointing at the fault commit
recorded in the ground truth. Needs `docker compose up -d`.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import redis
from run_apps import as_url
from run_smoke import REDIS_URL, ROOT, SmokeError, check, fetch_trace, services, throwaway_db

from rca_agent.cli import main as rca_agent_main
from rca_agent.cli import pinned_repo
from rca_agent.context import load_trace_context
from rca_agent.loop import Investigation, Investigator, dumps
from rca_agent.telemetry import AGENT_SPAN, SERVICE_NAME, setup_tracing
from rca_agent.tools import build_toolbox
from rca_agent.tools.repo import LocalGitRepo
from rca_agent.tools.traces import QueryClient
from rca_llm import FakeProvider, LLMClient, PriceTable, ProviderResponse, ToolUseBlock, Usage

FAULT = "rag-min-score-raised"
CONFIG = "apps/rag-qa/src/rca_rag_qa/config.py"
MODEL = "claude-haiku-5-5"


def call(box: Any, tool: str, **args: Any) -> Any:
    result = box.execute(tool, args)
    check(not result.is_error, f"{tool}({args}) failed: {result.content}")
    print(f"  ok  {tool:<15} {len(result.content):>6} chars")
    return json.loads(result.content)


def investigate(query_url: str, checkout: Path, truth: dict[str, Any]) -> None:
    trace_id, fault_commit = truth["trace_id"], truth["repo"]["fault_commit"]
    box = build_toolbox(QueryClient(query_url), trace_id, LocalGitRepo(checkout))

    tree = call(box, "get_trace")
    retrieve = next(s for s in tree["spans"] if s["name"] == "rag.retrieve")
    check(retrieve["attributes"].get("rag.retrieved_count") == 0, f"retrieve span: {retrieve}")
    check(retrieve["attributes"].get("rag.min_score") == 0.9, "min_score attribute missing")
    span = call(box, "get_span", span_id=retrieve["span_id"])
    check(span["resource"].get("vcs.ref.head.revision") == truth["repo"]["head"], "revision")

    logs = call(box, "get_logs", min_severity=13)["logs"]
    check(any("min_score" in str(entry["body"]) for entry in logs), f"no min_score warning: {logs}")
    found = call(box, "search_spans", name="rag.retrieve", attributes=["rag.retrieved_count=0"])
    check(any(s["trace_id"] == trace_id for s in found["spans"]), "search_spans missed the trace")

    deploy = call(box, "deploy_meta")
    check(deploy["current"]["vcs.revision"] == truth["repo"]["head"], "current revision")
    check("vcs.revision" in deploy["changed_since_previous"], f"deploy: {deploy}")

    facts = retrieve["facts"]
    source = call(box, "fetch_source", path=facts["code_filepath"], line=facts["code_lineno"])
    check(any("def retrieve" in line for line in source["lines"]), "retrieve() not in window")
    config = call(box, "fetch_source", path=CONFIG)
    line = next(int(text.split()[0]) for text in config["lines"] if "min_score: float" in text)
    blame = call(box, "git_blame", path=CONFIG, start_line=line, end_line=line)["lines"][0]
    check(blame["commit"] == fault_commit, f"blame {blame} != fault commit {fault_commit}")
    commits = call(box, "recent_commits", path=CONFIG)["commits"]
    check(commits[0]["sha"] == fault_commit, f"latest commit on config.py: {commits[0]}")
    shown = call(box, "show_commit", commit=fault_commit[:12])
    check("+    min_score: float = 0.9" in shown["diff"], "fault diff not shown")


def _force_remove(func: Any, path: str, _exc: BaseException) -> None:
    """rmtree retry for read-only files (git objects on Windows)."""
    os.chmod(path, 0o700)
    func(path)


def investigate_scripted(
    query_url: str, collector_url: str, checkout: Path, truth: dict[str, Any]
) -> None:
    """The loop (4.3) end to end on the real trace: scripted model, real tools, real ids;
    its own run traced to the collector (4.4)."""
    query = QueryClient(query_url)
    context = load_trace_context(query, truth["trace_id"])
    check(context.revision == truth["repo"]["head"], f"context revision {context.revision}")
    repo, ref = pinned_repo(checkout, context.revision, None)
    check(ref == truth["repo"]["head"], f"repo pinned to {ref}")
    retrieve = next(sid for sid, name in context.spans.items() if name == "rag.retrieve")
    fault_commit = truth["repo"]["fault_commit"]
    report = {
        "root_cause": "A commit raised the retrieval threshold to 0.9; no chunk qualifies.",
        "top3": [{"category": "misconfiguration", "statement": "min_score too high",
                  "culprit": {"span_name": "rag.retrieve", "file": CONFIG,
                              "symbol": "min_score", "commit": fault_commit},
                  "span_ids": [retrieve], "confidence": 0.8}],
        "evidence": [{"claim": "retrieval returned no chunks", "span_ids": [retrieve]}],
        "suggested_fix": "restore min_score to 0.2",
    }  # fmt: skip
    usage = Usage(input_tokens=2000, output_tokens=300)
    script = [
        ProviderResponse(MODEL, (ToolUseBlock("t1", "get_logs", {"min_severity": 13}),
                                 ToolUseBlock("t2", "git_blame", {"path": CONFIG,
                                              "start_line": 1, "end_line": 40})),
                         "tool_use", usage),
        ProviderResponse(MODEL, (ToolUseBlock("r1", "submit_report", report),), "tool_use", usage),
    ]  # fmt: skip
    client = LLMClient(FakeProvider(script), PriceTable.default())
    toolbox = build_toolbox(query, context.trace_id, repo)
    provider = setup_tracing(collector_url)
    investigator = Investigator(client, MODEL, toolbox, context, tracer_provider=provider)
    result = asyncio.run(investigator.run())
    provider.shutdown()
    check(result.status == "reported", f"loop: {result.status} {result.problems}")
    check(not any(c.is_error for c in result.tool_calls), f"tool errors: {result.tool_calls}")
    check(result.report is not None and result.report.culprit.commit == fault_commit, "culprit")
    print(
        f"  ok  loop            {result.status}, {len(result.tool_calls)} tool calls, "
        f"${result.cost.cost_usd:.4f}"
    )
    check_agent_trace(query_url, result)
    check_issue_draft(query_url, result, fault_commit)


def check_issue_draft(query_url: str, result: Investigation, fault_commit: str) -> None:
    """4.5: the stored result becomes a local draft, its citations re-checked."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "result.json"
        path.write_text(dumps(result), encoding="utf-8")
        code = rca_agent_main(["draft", str(path), "--query-url", query_url])
        check(code == 0, f"draft exited {code}")
        text = path.with_suffix(".issue.md").read_text(encoding="utf-8")
    check(fault_commit in text and result.trace_id in text, "draft misses commit or trace")
    check("was checked to exist" in text, "draft is not verified")
    print(f"  ok  issue draft     {len(text)} chars")


def check_agent_trace(query_url: str, result: Any) -> None:
    """The agent's own trace: root + one chat per step + one span per tool run + report."""
    check(result.agent_trace_id is not None, "the run has no agent trace id")
    expected = 1 + result.steps + len(result.tool_calls) + result.report_attempts
    tree = fetch_trace(query_url, result.agent_trace_id, expected)
    spans = {s["name"]: s for s in tree["spans"]}
    check(len(tree["spans"]) == expected, f"agent trace has {len(tree['spans'])} spans")
    check(tree["trace"]["service_name"] == SERVICE_NAME, f"service {tree['trace']}")
    root = spans[AGENT_SPAN]
    detail = json.loads(
        urllib.request.urlopen(  # noqa: S310 - local query API
            f"{query_url}/api/v1/traces/{result.agent_trace_id}/spans/{root['span_id']}"
        ).read()
    )
    attrs = detail["attributes"]
    check(attrs["rca.status"] == "reported", f"root status {attrs}")
    cost = attrs["rca.total_cost_usd"]
    check(cost == round(result.cost.cost_usd, 6), "cost differs from result")
    check(attrs["rca.duration_s"] == round(result.duration_s, 3), "duration differs")
    check(attrs["rca.investigated.trace_id"] == result.trace_id, "investigated trace id")
    check(detail["links"] and detail["links"][0]["trace_id"] == result.trace_id, "no link")
    check(f"chat {MODEL}" in spans and "execute_tool submit_report" in spans, f"{list(spans)}")
    check(spans[f"chat {MODEL}"]["facts"].get("gen_ai_request_model") == MODEL, "chat facts")
    print(f"  ok  agent trace     {expected} spans, ${cost:.4f}, {attrs['rca.duration_s']}s")


def main() -> int:
    run_id = uuid.uuid4().hex[:8]
    stream = f"rca:tools:{run_id}"
    logs = ROOT / ".smoke-logs" / f"tools-{run_id}"
    logs.mkdir(parents=True, exist_ok=True)
    fixture_dir = Path(tempfile.mkdtemp(prefix="rca-fixture-"))
    env = {**os.environ, "RCA_FIXTURE_DIR": str(fixture_dir), "PYTHONUNBUFFERED": "1"}
    cli = [sys.executable, "-m", "rca_faults.cli"]
    rds = redis.Redis.from_url(REDIS_URL)
    try:
        with throwaway_db() as dsn, services(dsn, stream, logs) as svc:
            for argv in (
                [*cli, "fixture", "build"],
                [*cli, "inject", FAULT, "--out", str(logs), "--collector", svc.collector_url,
                 "--query", svc.query_url, "--database-url", as_url(dsn),
                 "--redis-url", REDIS_URL, "--stream", stream],
            ):  # fmt: skip
                proc = subprocess.run(argv, env=env, cwd=ROOT, check=False)  # noqa: S603
                check(proc.returncode == 0, f"{' '.join(argv[3:5])} failed")
            truth = json.loads((logs / "ground_truth.json").read_text())["runs"][0]
            checkout = subprocess.run(  # noqa: S603 - fixed argv
                [*cli, "fixture", "checkout", FAULT], env=env, cwd=ROOT,
                capture_output=True, text=True, check=True,
            ).stdout.strip()  # fmt: skip
            investigate(svc.query_url, Path(checkout), truth)
            investigate_scripted(svc.query_url, svc.collector_url, Path(checkout), truth)
    except SmokeError as err:
        print(f"TOOLS SMOKE FAILED: {err}\n  logs: {logs}", file=sys.stderr)
        return 1
    finally:
        rds.delete(stream, f"{stream}:dead")
        rds.close()
        shutil.rmtree(fixture_dir, onexc=_force_remove)
    shutil.rmtree(logs, ignore_errors=True)
    print("TOOLS SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
