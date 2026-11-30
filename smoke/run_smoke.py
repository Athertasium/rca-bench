"""End-to-end smoke test: real OTel SDKs -> collector -> Redis -> worker -> Postgres -> query API.

    uv run python smoke/run_smoke.py            # needs `docker compose up -d` and
                                                # `npm ci --prefix smoke/js`

Isolated from the dev stack: a throwaway database (dropped afterwards), a unique
Redis stream, and free ports. Starts the collector, worker and query API as real
processes (the venv's python directly — killing a `uv run` wrapper orphans the server
on Windows), runs three emitters, then checks what the query API returns:

  * Python SDK, OTLP/protobuf  (current semconv names, escaped exception)
  * JS SDK,     OTLP/JSON      (legacy attribute names, recorded exception)
  * JS SDK,     OTLP/protobuf

Exit code 0 = all checks passed.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
import redis
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rca_collector.db.migrate import migrate

ROOT = Path(__file__).resolve().parent.parent
SMOKE = ROOT / "smoke"
JS_DIR = SMOKE / "js"
ADMIN_DSN = os.environ.get("DATABASE_URL", "postgresql://rca:rca@localhost:5432/rca")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
WAIT_S = 30.0


class SmokeError(AssertionError):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SmokeError(msg)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for(what: str, probe: Callable[[], Any], timeout: float = WAIT_S) -> Any:
    deadline = time.monotonic() + timeout
    last: object = None
    while time.monotonic() < deadline:
        try:
            result = probe()
        except (OSError, urllib.error.URLError, SmokeError) as err:
            last = err
        else:
            if result:
                return result
        time.sleep(0.25)
    raise SmokeError(f"timed out after {timeout:.0f}s waiting for {what} (last: {last})")


def get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310 - localhost only
        return json.loads(resp.read())


# --- isolated infrastructure ------------------------------------------------------------


@contextmanager
def throwaway_db() -> Iterator[str]:
    name = f"rca_smoke_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        params = conninfo_to_dict(ADMIN_DSN)
        params["dbname"] = name
        dsn = make_conninfo(**params)  # type: ignore[arg-type]
        try:
            with psycopg.connect(dsn, autocommit=True) as c:
                migrate(c)
            yield dsn
        finally:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


@dataclass
class Services:
    env: dict[str, str]
    collector_url: str
    query_url: str
    logs_dir: Path
    procs: list[tuple[str, subprocess.Popen[bytes]]] = field(default_factory=list)

    def start(self, name: str, module: str) -> None:
        log = (self.logs_dir / f"{name}.log").open("wb")
        proc = subprocess.Popen(  # noqa: S603 - fixed argv
            [sys.executable, "-m", module], env=self.env, stdout=log, stderr=subprocess.STDOUT
        )
        self.procs.append((name, proc))

    def assert_alive(self) -> None:
        for name, proc in self.procs:
            check(proc.poll() is None, f"{name} exited early (code {proc.returncode}); see logs")

    def stop(self) -> None:
        for _, proc in self.procs:
            proc.terminate()
        for _, proc in self.procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


@contextmanager
def services(dsn: str, stream: str, logs_dir: Path) -> Iterator[Services]:
    collector_port, query_port = free_port(), free_port()
    env = {
        **os.environ,
        "DATABASE_URL": dsn,
        "REDIS_URL": REDIS_URL,
        "OTLP_STREAM": stream,
        "COLLECTOR_HOST": "127.0.0.1",
        "COLLECTOR_PORT": str(collector_port),
        "QUERY_HOST": "127.0.0.1",
        "QUERY_PORT": str(query_port),
        "WORKER_NAME": "smoke-worker",
        "PYTHONUNBUFFERED": "1",
    }
    svc = Services(
        env=env,
        collector_url=f"http://127.0.0.1:{collector_port}",
        query_url=f"http://127.0.0.1:{query_port}",
        logs_dir=logs_dir,
    )
    try:
        svc.start("collector", "rca_collector.main")
        svc.start("worker", "rca_collector.worker.main")
        svc.start("query", "rca_collector.query.main")
        for url in (svc.collector_url, svc.query_url):

            def healthy(u: str = url) -> bool:
                svc.assert_alive()
                return bool(get_json(f"{u}/healthz"))

            wait_for(f"{url}/healthz", healthy)
        yield svc
    finally:
        svc.stop()


# --- emitters ---------------------------------------------------------------------------


def run_emitter(argv: list[str], cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(  # noqa: S603 - fixed argv
        argv, cwd=cwd, capture_output=True, text=True, timeout=60, check=False
    )
    if proc.returncode != 0:
        raise SmokeError(f"{argv[:2]} failed ({proc.returncode}):\n{proc.stderr}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    check(bool(lines), f"{argv[:2]} printed no result:\n{proc.stdout}\n{proc.stderr}")
    out: dict[str, Any] = json.loads(lines[-1])
    if proc.stderr.strip():
        print(f"  [{out['service']} stderr] {proc.stderr.strip()[:500]}")
    return out


# --- checks -----------------------------------------------------------------------------


def fetch_trace(query_url: str, trace_id: str, expected_spans: int) -> dict[str, Any]:
    def ready() -> dict[str, Any] | None:
        try:
            tree: dict[str, Any] = get_json(f"{query_url}/api/v1/traces/{trace_id}")
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            raise
        return tree if len(tree["spans"]) >= expected_spans else None

    result: dict[str, Any] = wait_for(f"trace {trace_id}", ready)
    return result


def fetch_logs(query_url: str, trace_id: str, expected: int) -> list[dict[str, Any]]:
    def ready() -> list[dict[str, Any]] | None:
        items: list[dict[str, Any]] = get_json(f"{query_url}/api/v1/traces/{trace_id}/logs")[
            "items"
        ]
        return items if len(items) >= expected else None

    result: list[dict[str, Any]] = wait_for(f"logs of {trace_id}", ready)
    return result


def check_common(
    run: dict[str, Any], tree: dict[str, Any], root_name: str, version: str
) -> dict[str, dict[str, Any]]:
    label = run["service"]
    by_name = {s["name"]: s for s in tree["spans"]}
    check(set(by_name) == set(run["spans"]), f"{label}: span names {sorted(by_name)}")
    for name, span_id in run["spans"].items():
        check(by_name[name]["span_id"] == span_id, f"{label}: span id mismatch for {name}")
    t = tree["trace"]
    check(t["root_span_name"] == root_name, f"{label}: root {t['root_span_name']!r}")
    check(t["service_name"] == label, f"{label}: trace service {t['service_name']!r}")
    check(t["span_count"] == len(run["spans"]), f"{label}: span_count {t['span_count']}")
    check(tree["spans"][0]["name"] == root_name and tree["spans"][0]["depth"] == 0, label)
    check(not any(s["is_orphan"] for s in tree["spans"]), f"{label}: orphan spans")
    check(not tree["truncated"], f"{label}: truncated")
    for s in tree["spans"]:
        check(s["facts"].get("service_version") == version, f"{label}: version on {s['name']}")
        check(s["facts"].get("deployment_id", "").startswith("deploy-"), f"{label}: deployment")
    return by_name


def check_python(run: dict[str, Any], tree: dict[str, Any], logs: list[dict[str, Any]]) -> None:
    label = run["service"]
    s = check_common(run, tree, "rag.answer", "2.0.0")
    check(tree["trace"]["error_count"] == 3, f"{label}: error_count {tree['trace']['error_count']}")
    retrieve = s["retrieve"]
    check(retrieve["status_code"] == "error", f"{label}: retrieve status")
    check(retrieve["facts"].get("exception_type", "").endswith("RetrieverEmptyError"), label)
    check(retrieve["facts"].get("exception_message") == "0 chunks for query", label)
    check(retrieve["facts"].get("code_filepath") == "smoke/py_emit.py", f"{label}: code path")
    check(retrieve["facts"].get("code_lineno") == 96, f"{label}: code line")
    check(retrieve["facts"].get("db_system") == "postgresql", f"{label}: db_system")
    chat = s["chat mock-model"]["facts"]
    check(chat.get("gen_ai_operation") == "chat", f"{label}: chat op {chat}")
    check(chat.get("gen_ai_provider") == "mock", label)
    check(chat.get("gen_ai_request_model") == "mock-model", label)
    check(chat.get("gen_ai_response_model") == "mock-model-001", label)
    check((chat.get("gen_ai_input_tokens"), chat.get("gen_ai_output_tokens")) == (300, 0), label)
    check(chat.get("http_status_code") == 429 and chat.get("error_type") == "429", label)
    embed = s["embeddings mock-embed"]["facts"]
    check(embed.get("gen_ai_operation") == "embeddings", f"{label}: embeddings op")
    root = s["rag.answer"]["facts"]
    check(root.get("code_function") == "smoke.answer", f"{label}: code fn {root}")
    check(root.get("deployment_environment") == "smoke", label)
    check(root.get("vcs_revision", "").startswith("fedcba98"), f"{label}: vcs")
    check_logs(
        label,
        logs,
        {"question received": "rag.answer", "retriever returned no chunks": "retrieve"},
        run,
    )


def check_js(run: dict[str, Any], tree: dict[str, Any], logs: list[dict[str, Any]]) -> None:
    label = run["service"]
    s = check_common(run, tree, "notes.pipeline", "1.2.3")
    check(tree["trace"]["error_count"] == 3, f"{label}: error_count {tree['trace']['error_count']}")
    by_id = {sp["span_id"]: sp for sp in tree["spans"]}
    http = s["POST /notes"]
    check(by_id[http["parent_span_id"]]["name"] == "execute_tool store_note", f"{label}: nesting")
    check(http["depth"] == 2 and http["facts"].get("http_status_code") == 503, f"{label}: http")
    tool = s["execute_tool store_note"]["facts"]
    check(tool.get("gen_ai_tool_name") == "store_note", f"{label}: tool name {tool}")
    check(tool.get("gen_ai_operation") == "execute_tool", label)
    check(tool.get("exception_type") == "StoreUnavailableError", f"{label}: exception {tool}")
    check(tool.get("exception_message") == "notes store returned 503", label)
    check(
        tool.get("code_filepath") == "smoke/js/emit.mjs" and tool.get("code_lineno") == 108, label
    )
    check(tool.get("code_function") == "NotesStore.storeNote", f"{label}: code fn {tool}")
    chat = s["chat mock-model"]["facts"]
    check(chat.get("gen_ai_provider") == "mock", f"{label}: legacy gen_ai.system {chat}")
    check((chat.get("gen_ai_input_tokens"), chat.get("gen_ai_output_tokens")) == (120, 30), label)
    check(chat.get("gen_ai_finish_reasons") == ["stop"], f"{label}: finish reasons")
    root = s["notes.pipeline"]["facts"]
    check(root.get("deployment_environment") == "smoke", f"{label}: legacy deployment.environment")
    check(root.get("vcs_revision", "").startswith("01234567"), f"{label}: git.commit.sha")
    check_logs(
        label,
        logs,
        {"pipeline started": "notes.pipeline", "failed to store note": "execute_tool store_note"},
        run,
    )


def check_logs(
    label: str, logs: list[dict[str, Any]], expected: dict[str, str], run: dict[str, Any]
) -> None:
    check(len(logs) == len(expected), f"{label}: {len(logs)} logs, expected {len(expected)}")
    for entry in logs:
        body = entry["body"]
        check(body in expected, f"{label}: unexpected log body {body!r}")
        check(entry["span_id"] == run["spans"][expected[body]], f"{label}: log {body!r} span")
        check(entry["service_name"] == label, f"{label}: log service")
        check(entry["severity_number"] in (9, 17), f"{label}: severity {entry['severity_number']}")


# --- main -------------------------------------------------------------------------------


def preflight() -> str:
    node = shutil.which("node")
    if node is None:
        raise SmokeError("node not found on PATH (JS SDK emitter needs Node >= 22.15)")
    if not (JS_DIR / "node_modules" / "@opentelemetry").is_dir():
        raise SmokeError("JS deps missing: run `npm ci --prefix smoke/js`")
    return node


def main() -> int:
    node = preflight()
    run_id = uuid.uuid4().hex[:8]
    stream = f"rca:smoke:{run_id}"
    logs_dir = ROOT / ".smoke-logs" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    rds = redis.Redis.from_url(REDIS_URL)
    started = time.monotonic()
    try:
        with throwaway_db() as dsn, services(dsn, stream, logs_dir) as svc:
            print(f"collector {svc.collector_url}  query {svc.query_url}  stream {stream}")
            emit = [sys.executable, str(SMOKE / "py_emit.py"), "--endpoint", svc.collector_url]
            runs = [run_emitter([*emit, "--run-id", run_id], ROOT)]
            for protocol in ("json", "protobuf"):
                js = [node, "emit.mjs", "--endpoint", svc.collector_url, "--protocol", protocol]
                runs.append(run_emitter([*js, "--run-id", run_id], JS_DIR))

            for run in runs:
                is_py = run["service"].startswith("smoke-py")
                tree = fetch_trace(svc.query_url, run["trace_id"], len(run["spans"]))
                logs = fetch_logs(svc.query_url, run["trace_id"], 2)
                dump = {"run": run, "tree": tree, "logs": logs}
                (logs_dir / f"{run['service']}.json").write_text(json.dumps(dump, indent=2))
                (check_python if is_py else check_js)(run, tree, logs)
                print(
                    f"  ok  {run['service']:<32} trace {run['trace_id']}  "
                    f"{len(tree['spans'])} spans, {len(logs)} logs"
                )

            failed = get_json(f"{svc.query_url}/api/v1/traces?failed=true")["items"]
            ours = {t["trace_id"] for t in failed}
            check(ours >= {r["trace_id"] for r in runs}, "failed-trace listing misses a run")
            dead = rds.xlen(f"{stream}:dead")
            check(dead == 0, f"{dead} entries dead-lettered")
            svc.assert_alive()
    except SmokeError as err:
        print(f"SMOKE FAILED: {err}\n  service logs: {logs_dir}", file=sys.stderr)
        return 1
    finally:
        rds.delete(stream, f"{stream}:dead")
        rds.close()
    shutil.rmtree(logs_dir, ignore_errors=True)
    print(f"SMOKE PASSED in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
