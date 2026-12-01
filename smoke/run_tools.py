"""The agent's tools on a real injected fault (step 4.2 done-when).

    uv run python smoke/run_tools.py

Throwaway stack (DB, stream, collector/worker/query), fixture built outside the repo,
`rca-faults inject rag-min-score-raised`, then every agent tool against the real query
API and the fault's standalone checkout. Checks that the evidence an investigator needs
is reachable: the empty retrieval, the warning log, the revision change since the
baseline, and git blame / recent_commits / show_commit pointing at the fault commit
recorded in the ground truth. Needs `docker compose up -d`.
"""

from __future__ import annotations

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
from run_smoke import REDIS_URL, ROOT, SmokeError, check, services, throwaway_db

from rca_agent.tools import build_toolbox
from rca_agent.tools.repo import LocalGitRepo
from rca_agent.tools.traces import QueryClient

FAULT = "rag-min-score-raised"
CONFIG = "apps/rag-qa/src/rca_rag_qa/config.py"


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
