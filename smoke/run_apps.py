"""Healthy-scenario smoke test for the 3 target apps (step 2.5 done-when).

    uv run python smoke/run_apps.py        # needs `docker compose up -d` and
                                           # `npm ci --prefix apps/notes-pipeline`

Same isolation as smoke/run_smoke.py (throwaway database, unique Redis stream, free
ports): starts the collector, worker, query API and mock-llm as real processes, then
runs every scenario of every app through its real CLI (`<app> run --scenario ID`, file
order, so setup scenarios such as `ingest` / `seed` come first). For each run it checks

  * the CLI exited 0 and reported `expectation_met: true`
  * the printed trace_id arrives in the collector as ONE tree: a single root named
    `<app> <command>` carrying the scenario id, no orphans, no error spans, and the
    spans this command must produce
  * every span carries `code.function.name` (span -> source mapping for the RCA agent)

Exit code 0 = all checks passed. On failure, service logs and trace dumps stay in
.smoke-logs/<run>/.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import redis
from psycopg.conninfo import conninfo_to_dict
from run_smoke import (
    REDIS_URL,
    ROOT,
    Services,
    SmokeError,
    check,
    free_port,
    get_json,
    services,
    throwaway_db,
    wait_for,
)

APPS = ROOT / "apps"
NOTES_DIR = APPS / "notes-pipeline"
WORKER_GROUP = "rca-workers"  # the worker's default consumer group


@dataclass(frozen=True)
class App:
    name: str  # service name and root-span prefix
    scenario_attr: str
    argv: tuple[str, ...]  # CLI prefix; `run --scenario ID` is appended


def apps(node: str) -> list[App]:
    py = sys.executable
    return [
        App("rag-qa", "rag.scenario", (py, "-m", "rca_rag_qa.cli")),
        App("tool-agent", "tool_agent.scenario", (py, "-m", "rca_tool_agent.cli")),
        App("notes-pipeline", "notes.scenario", (node, str(NOTES_DIR / "src" / "cli.ts"))),
    ]


def expected_tool_calls(app: App, scenario_id: str) -> list[str]:
    """From the scenario file, not the run's own output (that would be circular)."""
    data = json.loads((APPS / app.name / "scenarios.json").read_text(encoding="utf-8"))
    for sc in data["scenarios"]:
        if sc["id"] == scenario_id:
            calls: list[str] = sc["expect"].get("equals", {}).get("tool_calls", [])
            return calls
    raise SmokeError(f"{app.name}/{scenario_id} not in scenarios.json")


def required_spans(app: str, command: str, tool_calls: list[str]) -> set[str]:
    """Span names a healthy run of this command must produce (a subset of the tree)."""
    root = f"{app} {command}"
    if app == "rag-qa" and command == "ingest":
        return {root, "embeddings mock-embed", "INSERT rag_qa.chunks"}
    if app == "rag-qa":
        return {root, "rag.answer", "rag.retrieve", "embeddings mock-embed", "chat mock-model"}
    if app == "tool-agent" and command == "seed":
        return {root, "connect postgresql"}
    if app == "tool-agent":
        tools = {f"execute_tool {t}" for t in tool_calls}
        return {root, "invoke_agent tool-agent", "tool_agent.agent_step", "chat mock-model", *tools}
    stages = ("load_transcript", "summarize", "extract_actions", "store", "notify")
    return {root, "chat mock-model", *(f"notes.{s}" for s in stages)}


def list_scenarios(app: App) -> list[dict[str, Any]]:
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [*app.argv, "run", "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    check(proc.returncode == 0, f"{app.name} run --list failed:\n{proc.stderr}")
    listing: list[dict[str, Any]] = json.loads(proc.stdout)
    check(bool(listing), f"{app.name} has no scenarios")
    return listing


def run_scenario(app: App, scenario_id: str, env: dict[str, str]) -> dict[str, Any]:
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [*app.argv, "run", "--scenario", scenario_id],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    label = f"{app.name}/{scenario_id}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    check(bool(lines), f"{label} printed no JSON (exit {proc.returncode}):\n{proc.stderr}")
    result: dict[str, Any] = json.loads(lines[-1])
    check(proc.returncode == 0, f"{label} exited {proc.returncode}: {result}\n{proc.stderr}")
    check(
        result.get("expectation_met") is True,
        f"{label} expectation not met: {result.get('expectation_failures')}",
    )
    return result


def fetch_complete_trace(
    query_url: str, rds: redis.Redis, stream: str, trace_id: str
) -> dict[str, Any]:
    """The trace once the worker has committed everything the CLI exported.

    The CLI flushes its exporters before it exits, and the collector answers only after
    XADD; the worker XACKs + XDELs an entry only after its DB commit. So an empty stream
    with no pending entries means every span of this run is in Postgres."""

    def drained() -> bool:
        if rds.xlen(stream) != 0:
            return False
        try:
            pending = rds.xpending(stream, WORKER_GROUP)
        except redis.ResponseError:  # group not created yet
            return False
        return int(pending["pending"]) == 0

    wait_for(f"worker to drain {stream}", drained)
    tree: dict[str, Any] = get_json(f"{query_url}/api/v1/traces/{trace_id}")
    count = tree["trace"]["span_count"]
    check(count == len(tree["spans"]), f"trace {trace_id}: {len(tree['spans'])}/{count} spans")
    return tree


def check_tree(app: App, command: str, scenario_id: str, tree: dict[str, Any]) -> None:
    label = f"{app.name}/{scenario_id}"
    spans = tree["spans"]
    roots = [s for s in spans if s["depth"] == 0]
    check(len(roots) == 1, f"{label}: {len(roots)} roots")
    root = roots[0]
    check(root["name"] == f"{app.name} {command}", f"{label}: root {root['name']!r}")
    check(not root["is_orphan"], f"{label}: root has a missing parent")
    check(root["attributes"].get(app.scenario_attr) == scenario_id, f"{label}: no scenario attr")
    check(not tree["truncated"], f"{label}: tree truncated")
    orphans = [s["name"] for s in spans if s["is_orphan"]]
    check(not orphans, f"{label}: orphan spans {orphans}")
    errors = [s["name"] for s in spans if s["status_code"] == "error"]
    check(not errors and tree["trace"]["error_count"] == 0, f"{label}: error spans {errors}")
    services_seen = {s["service_name"] for s in spans}
    check(services_seen == {app.name}, f"{label}: services {services_seen}")
    required = required_spans(app.name, command, expected_tool_calls(app, scenario_id))
    missing = required - {s["name"] for s in spans}
    check(not missing, f"{label}: missing spans {sorted(missing)}")
    no_code = sorted({s["name"] for s in spans if "code.function.name" not in s["attributes"]})
    check(not no_code, f"{label}: spans without code.function.name {no_code}")


def start_mock_llm(svc: Services, app: str) -> str:
    """One mock-llm per app, loaded with only that app's replies: catch-all rules of
    different apps would otherwise shadow each other (first match wins).

    Not reset between scenarios: fine for healthy runs (replies depend on the prompt
    only); the fault injector must reset it between runs (ids, call counters, faults)."""
    port = free_port()
    config = str(APPS / app / "mock")
    svc.env.update(MOCK_LLM_HOST="127.0.0.1", MOCK_LLM_PORT=str(port), MOCK_LLM_CONFIG=config)
    svc.start(f"mock-llm-{app}", "rca_mock_llm.main")
    url = f"http://127.0.0.1:{port}"

    def healthy() -> bool:
        svc.assert_alive()
        return bool(get_json(f"{url}/v1/models"))

    wait_for(f"mock-llm for {app}", healthy)
    return url


def as_url(dsn: str) -> str:
    """libpq `key=value` conninfo -> postgresql:// URL (node-postgres only parses URLs)."""
    p = conninfo_to_dict(dsn)
    auth = quote(str(p.get("user", "")), safe="")
    if p.get("password"):
        auth += ":" + quote(str(p["password"]), safe="")
    host = f"{p.get('host', 'localhost')}:{p.get('port', 5432)}"
    return f"postgresql://{auth}@{host}/{quote(str(p['dbname']), safe='')}"


def preflight() -> str:
    node = shutil.which("node")
    if node is None:
        raise SmokeError("node not found on PATH (notes-pipeline needs Node >= 22.18)")
    if not (NOTES_DIR / "node_modules" / "@opentelemetry").is_dir():
        raise SmokeError("notes-pipeline deps missing: run `npm ci --prefix apps/notes-pipeline`")
    return node


def main() -> int:
    node = preflight()
    run_id = uuid.uuid4().hex[:8]
    stream = f"rca:apps:{run_id}"
    logs_dir = ROOT / ".smoke-logs" / f"apps-{run_id}"
    logs_dir.mkdir(parents=True, exist_ok=True)
    rds = redis.Redis.from_url(REDIS_URL)
    started = time.monotonic()
    runs = 0
    try:
        with throwaway_db() as dsn, services(dsn, stream, logs_dir) as svc:
            print(f"collector {svc.collector_url}  query {svc.query_url}  stream {stream}")
            for app in apps(node):
                env = {
                    **os.environ,
                    "DATABASE_URL": as_url(dsn),
                    "MOCK_LLM_URL": start_mock_llm(svc, app.name),
                    "OTEL_EXPORTER_OTLP_ENDPOINT": svc.collector_url,
                    "PYTHONUNBUFFERED": "1",
                }
                for scenario in list_scenarios(app):
                    sid, command = scenario["id"], scenario["command"]
                    result = run_scenario(app, sid, env)
                    tree = fetch_complete_trace(svc.query_url, rds, stream, result["trace_id"])
                    dump = {"result": result, "tree": tree}
                    (logs_dir / f"{app.name}-{sid}.json").write_text(json.dumps(dump, indent=2))
                    check_tree(app, command, sid, tree)
                    runs += 1
                    print(
                        f"  ok  {app.name + '/' + sid:<36} trace {result['trace_id']}  "
                        f"{len(tree['spans'])} spans"
                    )
            dead = rds.xlen(f"{stream}:dead")
            check(dead == 0, f"{dead} entries dead-lettered")
            svc.assert_alive()
    except Exception as err:  # any failure: say where the logs are
        kind = "" if isinstance(err, SmokeError) else f"{type(err).__name__}: "
        print(f"APPS SMOKE FAILED: {kind}{err}\n  logs + trace dumps: {logs_dir}", file=sys.stderr)
        return 1
    finally:
        rds.delete(stream, f"{stream}:dead")
        rds.close()
    shutil.rmtree(logs_dir, ignore_errors=True)
    print(f"APPS SMOKE PASSED: {runs} scenarios in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
