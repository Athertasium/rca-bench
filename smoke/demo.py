"""Demo screenshots of one benchmark case -> docs/demo/*.png (step 6.2).

    uv run python smoke/demo.py [--out bench/results/raw/bench-heldout33-r2]
                                [--fault rag-search-order-flipped]

From a scored benchmark run (its database must still exist, i.e. not `rca-bench clean`ed):
  1. jaeger-trace.png  the investigated trace, replayed from Postgres into Jaeger
                       (`docker compose --profile jaeger`). Logs that belong to a span are
                       added to it as span events named "log", so Jaeger shows them.
  2. rca-report.png    the agent's report next to the ground truth and the case's score
  3. draft-issue.png   the drafted GitHub issue, citations re-checked against the trace
Screenshots are taken with headless Chrome or Edge. Intermediate files go to
.smoke-logs/demo/. Needs Docker; makes no LLM call and posts nothing.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from run_smoke import ROOT, SmokeError, free_port, get_json, wait_for

from rca_bench import stores

DEFAULT_OUT = ROOT / "bench" / "results" / "raw" / "bench-heldout33-r2"
DEST = ROOT / "docs" / "demo"
WORK = ROOT / ".smoke-logs" / "demo"
JAEGER_UI = "http://127.0.0.1:16686"
JAEGER_OTLP = "http://127.0.0.1:14318/v1/traces"
KINDS = {"unspecified": 0, "internal": 1, "server": 2, "client": 3, "producer": 4, "consumer": 5}
STATUS = {"unset": 0, "ok": 1, "error": 2}
BROWSERS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)


class DemoError(Exception):
    pass


# --- the case ------------------------------------------------------------------------------


def load_case(out: Path, fault: str) -> dict[str, Any]:
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    truth = json.loads((out / "inject" / "ground_truth.json").read_text(encoding="utf-8"))
    runs = [r for r in truth["runs"] if r["fault_id"] == fault and r["valid"]]
    if not runs:
        raise DemoError(f"{fault} is not a valid run of {out}")
    score = json.loads((out / "score.json").read_text(encoding="utf-8"))
    row = next(r for r in score["rows"] if r["fault_id"] == fault)
    report_file = out / "reports" / f"r{runs[0]['repeat']}" / f"{fault}.json"
    return {
        "database": f"rca_bench_{run['run_id']}",
        "truth": runs[0],
        "row": row,
        "price_as": score.get("price_as"),
        "result_file": report_file,
        "result": json.loads(report_file.read_text(encoding="utf-8")),
    }


def read_trace(db_url: str, trace_id: str) -> tuple[list[Any], list[Any], list[Any]]:
    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        spans = conn.execute(
            "SELECT * FROM spans WHERE trace_id = %s ORDER BY start_ns", (trace_id,)
        ).fetchall()
        events = conn.execute(
            "SELECT * FROM span_events WHERE trace_id = %s ORDER BY event_index", (trace_id,)
        ).fetchall()
        logs = conn.execute(
            "SELECT * FROM logs WHERE trace_id = %s ORDER BY time_ns", (trace_id,)
        ).fetchall()
    if not spans:
        raise DemoError(f"trace {trace_id} is not in the database (was the run cleaned?)")
    return spans, events, logs


# --- OTLP/JSON for Jaeger --------------------------------------------------------------------


def any_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [any_value(v) for v in value]}}
    if isinstance(value, dict):
        return {"kvlistValue": {"values": key_values(value)}}
    return {"stringValue": "" if value is None else str(value)}


def key_values(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": any_value(v)} for k, v in attrs.items()]


def _log_event(log: dict[str, Any]) -> dict[str, Any]:
    body = log["body"] if isinstance(log["body"], str) else json.dumps(log["body"])
    attrs = {"severity": log["severity_text"] or str(log["severity_number"]), "message": body}
    return {
        "name": "log",
        "timeUnixNano": str(log["time_ns"] or 0),
        "attributes": key_values(attrs),
    }


def to_otlp(spans: list[Any], events: list[Any], logs: list[Any]) -> dict[str, Any]:
    by_span: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        by_span.setdefault(e["span_id"], []).append(
            {
                "name": e["name"],
                "timeUnixNano": str(e["time_ns"]),
                "attributes": key_values(e["attributes"]),
            }
        )
    for log in logs:
        if log["span_id"]:
            by_span.setdefault(log["span_id"], []).append(_log_event(log))
    resources: dict[str, dict[str, Any]] = {}
    for s in spans:
        key = json.dumps(s["resource_attributes"], sort_keys=True)
        group = resources.setdefault(key, {"resource": s["resource_attributes"], "spans": []})
        group["spans"].append(
            {
                "traceId": s["trace_id"],
                "spanId": s["span_id"],
                **({"parentSpanId": s["parent_span_id"]} if s["parent_span_id"] else {}),
                "name": s["name"],
                "kind": KINDS.get(s["kind"], 0),
                "startTimeUnixNano": str(s["start_ns"]),
                "endTimeUnixNano": str(s["end_ns"]),
                "attributes": key_values(s["attributes"]),
                "events": by_span.get(s["span_id"], []),
                "status": {
                    "code": STATUS.get(s["status_code"], 0),
                    **({"message": s["status_message"]} if s["status_message"] else {}),
                },
            }
        )
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": key_values(g["resource"])},
                "scopeSpans": [{"scope": {"name": "rca-bench replay"}, "spans": g["spans"]}],
            }
            for g in resources.values()
        ]
    }


def jaeger_spans(trace_id: str) -> int:
    """Spans Jaeger holds for the trace (it answers 404 until it has any)."""
    try:
        found = get_json(f"{JAEGER_UI}/api/traces/{trace_id}").get("data") or []
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return 0
        raise
    return len(found[0]["spans"]) if found else 0


def replay_into_jaeger(payload: dict[str, Any], trace_id: str, span_count: int) -> None:
    code = subprocess.run(
        ["docker", "compose", "--profile", "jaeger", "up", "-d", "jaeger"],  # noqa: S607
        cwd=ROOT,
        check=False,
    ).returncode
    if code != 0:
        raise DemoError("could not start Jaeger (docker compose --profile jaeger up -d jaeger)")
    wait_for("Jaeger UI", lambda: get_json(f"{JAEGER_UI}/api/services"), timeout=60)
    if jaeger_spans(trace_id):
        return  # already replayed (Jaeger keeps it until restarted); sending again duplicates
    request = urllib.request.Request(
        JAEGER_OTLP, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    wait_for("Jaeger OTLP receiver", lambda: urllib.request.urlopen(request, timeout=10).status)  # noqa: S310

    wait_for("trace in Jaeger", lambda: jaeger_spans(trace_id) >= span_count, timeout=60)


# --- the drafted issue -----------------------------------------------------------------------


@contextmanager
def query_api(db_url: str) -> Iterator[str]:
    port = free_port()
    env = {**os.environ, "DATABASE_URL": db_url, "QUERY_HOST": "127.0.0.1", "QUERY_PORT": str(port)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "rca_collector.query.main"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        wait_for("query API", lambda: get_json(f"{url}/healthz"))
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def draft_issue(result_file: Path, db_url: str) -> str:
    case = WORK / "case.json"
    shutil.copyfile(result_file, case)
    issue = WORK / "case.issue.md"
    with query_api(db_url) as url:
        argv = [sys.executable, "-m", "rca_agent.cli", "draft", str(case), "--query-url", url]
        code = subprocess.run(  # noqa: S603 - fixed argv
            [*argv, "--out", str(issue), "--force"], check=False
        ).returncode
    if code != 0:
        raise DemoError(f"rca-agent draft failed (exit {code})")
    return issue.read_text(encoding="utf-8")


# --- HTML ------------------------------------------------------------------------------------

_ESCAPED = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|~>])")
_BOLD = re.compile(r"\*\*(.+?)\*\*")


def inline_md(text: str) -> str:
    """The subset rca_agent.markdown writes: `code`, **bold** and backslash escapes."""
    parts = text.split("`")
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            out.append(f"<code>{html.escape(part)}</code>")
        else:
            out.append(_BOLD.sub(r"<strong>\1</strong>", html.escape(_ESCAPED.sub(r"\1", part))))
    return "".join(out)


def markdown_html(md: str) -> str:
    out: list[str] = []
    open_list = ""
    for line in md.splitlines():
        nested = re.match(r"\s{2,}- (.*)", line)
        if nested and open_list:  # a sub-item of the open list item
            out[-1] = (
                out[-1].removesuffix("</li>") + f"<ul><li>{inline_md(nested[1])}</li></ul></li>"
            )
            continue
        if line.startswith("<!--"):  # invisible on GitHub too
            continue
        item = re.match(r"(- |\d+\. )(.*)", line)
        tag = ("ul" if item[1] == "- " else "ol") if item else ""
        if open_list and tag != open_list:
            out.append(f"</{open_list}>")
            open_list = ""
        if item:
            if not open_list:
                out.append(f"<{tag}>")
                open_list = tag
            out.append(f"<li>{inline_md(item[2])}</li>")
        elif line.strip() == "---":
            out.append("<hr>")
        elif line.startswith("## "):
            out.append(f"<h2>{inline_md(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{inline_md(line[2:])}</h1>")
        elif line.strip():
            out.append(f"<p>{inline_md(line)}</p>")
    if open_list:
        out.append(f"</{open_list}>")
    return "\n".join(out)


CSS = """
:root { --ink:#1d2330; --muted:#5d6678; --line:#dfe3ea; --ok:#167a4a; --accent:#3b5bdb;
        --chip:#eef1f6; --bg:#f6f7f9; }
* { box-sizing:border-box; }
body { margin:0; padding:28px 32px; font:15px/1.5 "Segoe UI", system-ui, sans-serif;
       color:var(--ink); background:var(--bg); }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:15px; margin:22px 0 8px;
     text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
code, .chip { font:12.5px/1.4 "Cascadia Mono", Consolas, monospace; background:var(--chip);
       border-radius:4px; padding:1px 5px; }
.card { background:#fff; border:1px solid var(--line); border-radius:10px; padding:18px 20px; }
.sub { color:var(--muted); margin:0 0 18px; }
.strip { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:18px; }
.stat { background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px 14px; }
.stat b { display:block; font-size:18px; } .stat span { color:var(--muted); font-size:12.5px; }
.stat.ok b { color:var(--ok); }
.cols { display:grid; grid-template-columns:1.25fr 1fr; gap:16px; }
.truth { border-style:dashed; background:#fbfbfc; }
.culprit { margin-top:10px; display:flex; flex-wrap:wrap; gap:6px; }
.hyp { display:grid; grid-template-columns:150px 1fr 54px; gap:12px; align-items:center;
       padding:8px 0; border-top:1px solid var(--line); }
.hyp:first-of-type { border-top:0; }
.bar { height:8px; background:var(--chip); border-radius:4px; overflow:hidden; }
.bar i { display:block; height:100%; background:var(--accent); }
.ev { padding:7px 0; border-top:1px solid var(--line); } .ev:first-of-type { border-top:0; }
.ev .chip { margin-left:6px; }
ul, ol { padding-left:22px; } li { margin:4px 0; } li ul { padding-left:18px; color:var(--muted); }
hr { border:0; border-top:1px solid var(--line); margin:18px 0; }
.issue h1 { font-size:20px; } .issue { max-width:1100px; }
"""


def page(title: str, body: str) -> str:
    return (
        f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )


def _culprit_chips(culprit: dict[str, Any]) -> str:
    names = {"span_name": "span", "span": "span", "file": "file", "symbol": "symbol",
             "config_key": "config", "commit": "commit"}  # fmt: skip
    chips = []
    for key, label in names.items():
        value = culprit.get(key)
        if value:
            shown = str(value)[:12] if key == "commit" else str(value)
            chips.append(f'<span class="chip">{label}: {html.escape(shown)}</span>')
    return f'<div class="culprit">{"".join(chips)}</div>'


def _stat(value: str, label: str, ok: bool = False) -> str:
    cls = "stat ok" if ok else "stat"
    return f'<div class="{cls}"><b>{html.escape(value)}</b><span>{html.escape(label)}</span></div>'


def report_html(case: dict[str, Any]) -> str:
    report, truth, row = case["result"]["report"], case["truth"], case["row"]
    lead = report["top3"][0]
    price = (case["price_as"] or "").split("/")[-1]
    strip = "".join(
        [
            _stat("✓ top-1" if row["top1"] else "✗", "matches the ground truth", ok=row["top1"]),
            _stat(str(row["steps"]), "agent steps"),
            _stat(f"{row['duration_s']:.0f} s", "wall time"),
            _stat(f"${row['priced_as_usd']:.3f}", f"at {price} prices"),
            _stat(str(len(report["evidence"])), "evidence claims, all span-cited"),
        ]
    )
    hyps = "".join(
        f'<div class="hyp"><span class="chip">{html.escape(h["category"])}</span>'
        f"<span>{inline_md(h['statement'])}</span>"
        f'<span><div class="bar"><i style="width:{h["confidence"] * 100:.0f}%"></i></div>'
        f"{h['confidence'] * 100:.0f}%</span></div>"
        for h in report["top3"]
    )
    evidence = "".join(
        f'<div class="ev">{inline_md(e["claim"])}'
        + "".join(f'<span class="chip">{html.escape(s)}</span>' for s in e["span_ids"])
        + "</div>"
        for e in report["evidence"]
    )
    silent = "silent: wrong answer, no error spans" if truth["silent"] else truth["outcome"]
    body = f"""
<h1>RCA report: trace <code>{html.escape(report["trace_id"])}</code></h1>
<p class="sub">{html.escape(truth["app"])} · {html.escape(silent)} ·
 the agent saw only traces and the service's git repo</p>
<div class="strip">{strip}</div>
<div class="cols">
 <div class="card"><h2 style="margin-top:0">Agent's root cause</h2>
  {inline_md(report["root_cause"])}{_culprit_chips(lead["culprit"])}</div>
 <div class="card truth"><h2 style="margin-top:0">Ground truth (hidden from the agent)</h2>
  {inline_md(truth["root_cause"])}{_culprit_chips(truth["culprits"][0])}</div>
</div>
<h2>Hypotheses</h2><div class="card">{hyps}</div>
<h2>Evidence</h2><div class="card">{evidence}</div>
<h2>Suggested fix</h2><div class="card">{inline_md(report["suggested_fix"])}</div>
"""
    return page("RCA report", body)


def issue_html(md: str) -> str:
    return page("Draft issue", f'<div class="card issue">{markdown_html(md)}</div>')


# --- screenshots -----------------------------------------------------------------------------


def browser() -> Path:
    for path in BROWSERS:
        if path.exists():
            return path
    found = shutil.which("chrome") or shutil.which("msedge")
    if found is None:
        raise DemoError("no Chrome or Edge found for the screenshots")
    return Path(found)


def screenshot(url: str, target: Path, width: int, height: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:  # never touch the user's own profile
        argv = [
            str(browser()), "--headless=new", "--disable-gpu", "--hide-scrollbars",
            f"--user-data-dir={profile}", f"--window-size={width},{height}",
            "--virtual-time-budget=15000", f"--screenshot={target}", url,
        ]  # fmt: skip
        subprocess.run(argv, check=False, capture_output=True, timeout=120)  # noqa: S603
    if not target.exists() or target.stat().st_size == 0:
        raise DemoError(f"no screenshot written for {url}")


# --- main ------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fault", default="rag-search-order-flipped")
    parser.add_argument("--report-height", type=int, default=1250)
    parser.add_argument("--issue-height", type=int, default=1540)
    args = parser.parse_args()
    try:
        case = load_case(args.out, args.fault)
        admin = os.environ.get("DATABASE_URL") or "postgresql://rca:rca@127.0.0.1:5432/rca"
        db_url = stores.database_url(admin, case["database"])
        trace_id = case["truth"]["trace_id"]
        WORK.mkdir(parents=True, exist_ok=True)

        spans, events, logs = read_trace(db_url, trace_id)
        replay_into_jaeger(to_otlp(spans, events, logs), trace_id, len(spans))
        culprit = case["result"]["report"]["top3"][0]["culprit"]["span_id"]
        jaeger = f"{JAEGER_UI}/trace/{trace_id}?uiEmbed=v0&uiFind={culprit}"
        screenshot(jaeger, DEST / "jaeger-trace.png", 1440, 570)

        report = WORK / "rca-report.html"
        report.write_text(report_html(case), encoding="utf-8")
        screenshot(report.as_uri(), DEST / "rca-report.png", 1280, args.report_height)

        issue = WORK / "draft-issue.html"
        issue.write_text(issue_html(draft_issue(case["result_file"], db_url)), encoding="utf-8")
        screenshot(issue.as_uri(), DEST / "draft-issue.png", 1180, args.issue_height)
    except (DemoError, SmokeError, OSError, psycopg.Error, KeyError, StopIteration) as err:
        print(f"demo: {err}", file=sys.stderr)
        return 2
    print(f"wrote {', '.join(str(p.relative_to(ROOT)) for p in sorted(DEST.glob('*.png')))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
