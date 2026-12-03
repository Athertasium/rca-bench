"""Baselines: what a root cause costs without an agent.

    heuristic    blame the deepest errored span; category from its error facts. No LLM.
    single-call  one LLM call (the run's model and settings) over the whole raw trace and
                 its logs, no tools, no repair of a rejected report

Both answer the same traces as the agent, in the same result format, and are scored by the
same code. Neither sees the source repository or other traces: that is what the agent adds.
Results: <out>/baselines/<name>/ (reports/, reports.json, baseline.json, score.json).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rca_agent.loop import Investigation, dumps
from rca_agent.prompts import CATEGORY_GUIDE
from rca_agent.report import (
    REPORT_TOOL_NAME,
    Category,
    RcaReport,
    ReportError,
    parse_report,
    report_tool_schema,
)
from rca_agent.tools.base import ToolError
from rca_agent.tools.traces import QueryClient
from rca_bench.config import AgentConfig, RunConfig, agent_code_hash, write_json
from rca_bench.errors import BenchError
from rca_bench.investigate import Investigate, Job
from rca_llm import (
    CompletionRequest,
    LLMClient,
    LLMError,
    LLMSettings,
    Message,
    ToolSpec,
    summarize,
)

BASELINES = "baselines"
BASELINE_FILE = "baseline.json"
HEURISTIC = "heuristic"
SINGLE_CALL = "single-call"
NAMES = (HEURISTIC, SINGLE_CALL)
MAX_TRACE_CHARS = 240_000
CLIPS = (4000, 1000, 250)  # longest string kept, tried in order until the trace fits
Span = Mapping[str, Any]


def directory(out: Path, name: str) -> Path:
    return out / BASELINES / name


# --- frozen configuration ------------------------------------------------------------------


def _own_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze(out: Path, run: RunConfig, name: str) -> Path:
    """The baseline's directory; refuses to continue one made by other code or settings."""
    uses_llm = name == SINGLE_CALL
    frozen = {
        "version": 1,
        "name": name,
        "llm": json.loads(json.dumps(asdict(run.agent))) if uses_llm else None,
        # not the whole harness: a fix in the scorer must not discard answers
        "code_sha256": [_own_hash(), agent_code_hash() if uses_llm else ""],
    }
    home = directory(out, name)
    path = home / BASELINE_FILE
    if not path.exists():
        write_json(path, frozen)
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise BenchError(f"unreadable {path}: {err}") from err
    if existing != frozen:
        raise BenchError(
            f"{home} was made by other code or settings; delete it to start this baseline over"
        )
    return home


# --- result ---------------------------------------------------------------------------------


def _result(
    trace_id: str, model: str, started: float, report: RcaReport | None, **extra: Any
) -> Investigation:
    return Investigation(
        trace_id=trace_id,
        model=model,
        report=report,
        tool_calls=(),
        duration_s=time.perf_counter() - started,
        **extra,
    )


# --- (a) heuristic --------------------------------------------------------------------------


def category(span: Span) -> Category:
    """From the error facts alone; conventional meanings of statuses and error names. (Words
    such as invalid_tool were chosen knowing the apps: if anything this favours the baseline.)"""
    facts = span["facts"]
    status = facts.get("http_status_code") or 0
    said = " ".join(
        str(facts.get(k) or "") for k in ("error_type", "exception_type", "exception_message")
    )
    words = f"{said} {span.get('status_message') or ''}".lower()
    if status == 429 or "ratelimit" in words or "rate limit" in words:
        return Category.RATE_LIMIT
    if "timeout" in words or "timed out" in words or status in (408, 504):
        return Category.TIMEOUT
    if status >= 500 or "refused" in words or "connection" in words or "unavailable" in words:
        return Category.DEPENDENCY_OUTAGE
    if status in (401, 403, 404) or "not_found" in words or "not found" in words:
        return Category.MISCONFIGURATION
    if "validation" in words or "schema" in words or "invalid_tool" in words or "parse" in words:
        return Category.BROKEN_TOOL_SCHEMA
    return Category.BAD_DEPLOY  # an exception of the program's own


def _culprit(span: Span) -> dict[str, Any]:
    facts = span["facts"]
    culprit = {"span_id": span["span_id"], "span_name": span["name"][:200]}
    file = facts.get("code_filepath")
    if file and not file.startswith("/") and "\\" not in file and ":" not in file:
        culprit["file"] = file
        if facts.get("code_function"):
            culprit["symbol"] = facts["code_function"][:200]
    return culprit


def deepest_errors(spans: Sequence[Span]) -> list[Span]:
    """At most three errored spans: deepest first, the later one on a tie; one per name."""
    errored = [s for s in spans if s["status_code"] == "error"]
    ranked = sorted(errored, key=lambda s: (s["depth"], s["end_ns"], s["span_id"]), reverse=True)
    by_name: dict[str, Span] = {}
    for span in ranked:
        by_name.setdefault(span["name"], span)
    return list(by_name.values())[:3]


def heuristic_report(trace_id: str, spans: Sequence[Span]) -> RcaReport:
    blamed = deepest_errors(spans)
    shares = (0.6, 0.3, 0.1)
    categories = [category(s) for s in blamed]
    if not blamed:  # nothing errored: the heuristic has no idea
        blamed, categories, shares = [spans[0]], [Category.OTHER], (0.0, 0.0, 0.0)
    top3 = [
        {
            "category": kind,
            "culprit": _culprit(span),
            "statement": f"span {span['name']} is {span['status_code']}"[:1000],
            "span_ids": [span["span_id"]],
            "confidence": share,
        }
        for span, kind, share in zip(blamed, categories, shares, strict=False)
    ]
    data = {
        "trace_id": trace_id,
        "root_cause": top3[0]["statement"],
        "top3": top3,
        "evidence": [{"claim": top3[0]["statement"], "span_ids": top3[0]["span_ids"]}],
        "suggested_fix": "none (heuristic)",
    }
    return parse_report(data, trace_id=trace_id, spans={s["span_id"]: s["name"] for s in spans})


def heuristic(job: Job, out: Path) -> str | None:
    started = time.perf_counter()
    try:
        tree = QueryClient(job.query_url).get(f"/api/v1/traces/{job.trace_id}")
    except ToolError as err:
        return f"cannot read the trace: {err}"
    spans = tree["spans"]
    if not spans or tree["omitted_spans"]:
        return "the trace is empty or not complete"
    report = heuristic_report(job.trace_id, spans)
    result = _result(
        job.trace_id, HEURISTIC, started, report,
        status="reported", steps=0, report_attempts=1, cost=summarize([]),
    )  # fmt: skip
    out.write_text(dumps(result), encoding="utf-8")
    return None


# --- (b) one LLM call -----------------------------------------------------------------------

SINGLE_CALL_PROMPT = f"""\
You are a site-reliability engineer doing root-cause analysis of one failed or wrong-output
request, recorded as an OpenTelemetry trace. You get the raw trace and its logs. Answer with
one call of {REPORT_TOOL_NAME}; there is no second turn, and plain text is not recorded.

Prefer the cause over the symptom: the deepest error span is often only where a failure
surfaced. Errors that were retried successfully, and slow spans that did not change the
outcome, are usually not the root cause. A request can go wrong without any error span: look
for warnings and suspicious values.

Report rules:
- Every evidence claim and hypothesis cites the span ids that show it, exactly as given.
- top3 holds 1-3 competing causes, most likely first: different explanations, at most one of
  which is true. Confidences are probabilities and sum to at most 1.
- A culprit locates the cause as precisely as the evidence allows: the span, the file and
  symbol, the configuration key (environment variable name) and/or the commit SHA. Only name
  what you have evidence for.
- Categories:
{CATEGORY_GUIDE}"""

_REDUNDANT = frozenset({"trace_id", "start_time", "end_time", "time", "facts", "child_count"})


def _slim(value: Any, clip: int) -> Any:
    """Without fields that repeat others, and with long strings cut."""
    if isinstance(value, Mapping):
        return {k: _slim(v, clip) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_slim(v, clip) for v in value]
    if isinstance(value, str) and len(value) > clip:
        return f"{value[:clip]}... [{len(value) - clip} more characters]"
    return value


def _records(items: Sequence[Span], clip: int) -> list[Any]:
    return [_slim({k: v for k, v in s.items() if k not in _REDUNDANT}, clip) for s in items]


def _timed(spans: Sequence[Span]) -> list[Span]:
    """With milliseconds since the trace started, as the agent's tools give them."""
    starts = [s["start_ns"] for s in spans]
    return [
        {**{k: v for k, v in s.items() if k not in ("start_ns", "end_ns", "duration_ns")},
         "start_ms": round((s["start_ns"] - min(starts)) / 1e6, 3),
         "duration_ms": round((s["end_ns"] - s["start_ns"]) / 1e6, 3)}
        for s in spans
    ]  # fmt: skip


def raw_trace(trace: Mapping[str, Any]) -> str:
    """The whole trace as JSON; only if it is too long are long strings cut."""
    for clip in (MAX_TRACE_CHARS, *CLIPS):
        slim = {
            "resource": _slim(trace["resource"], clip),
            "spans": _records(_timed(trace["spans"]), clip),
            "logs": _records(trace["logs"], clip),
        }
        text = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
        if len(text) <= MAX_TRACE_CHARS:
            return text
    raise BenchError(f"the trace does not fit into one call ({len(text)} characters)")


def read_trace(client: QueryClient, trace_id: str) -> dict[str, Any]:
    tree = client.get(f"/api/v1/traces/{trace_id}")
    if not tree["spans"] or tree["omitted_spans"]:
        raise BenchError(f"trace {trace_id} is empty or not complete")
    root = tree["trace"]["root_span_id"] or tree["spans"][0]["span_id"]
    logs: list[Any] = []
    cursor: str | None = None
    while True:
        page = client.get(f"/api/v1/traces/{trace_id}/logs", {"limit": 200, "cursor": cursor})
        logs += page["items"]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    detail = client.get(f"/api/v1/traces/{trace_id}/spans/{root}")
    return {"resource": detail["resource_attributes"], "spans": tree["spans"], "logs": logs}


def _request(agent: AgentConfig, trace: Mapping[str, Any], trace_id: str) -> CompletionRequest:
    tool = ToolSpec(REPORT_TOOL_NAME, "Submit the root-cause analysis.", report_tool_schema())
    return CompletionRequest(
        model=agent.model,
        system=SINGLE_CALL_PROMPT,
        messages=(Message.user(f"Trace {trace_id}:\n\n{raw_trace(trace)}"),),
        tools=(tool,),
        max_tokens=agent.max_output_tokens,
        temperature=agent.temperature,
    )


async def ask(
    client: LLMClient, agent: AgentConfig, trace: Mapping[str, Any], trace_id: str
) -> Investigation:
    started = time.perf_counter()
    request = _request(agent, trace, trace_id)
    try:
        completion = await client.complete(request)
    except LLMError as err:
        return _result(
            trace_id, agent.model, started, None, status="llm_error", steps=0,
            report_attempts=0, cost=summarize([]), error=f"{type(err).__name__}: {err}",
        )  # fmt: skip
    call = next((c for c in completion.tool_calls if c.name == REPORT_TOOL_NAME), None)
    report: RcaReport | None = None
    problems: tuple[str, ...] = ("no report was submitted",)
    if call is not None:
        data = dict(call.input) if isinstance(call.input, Mapping) else call.input
        if isinstance(data, dict):
            data.setdefault("trace_id", trace_id)
        names = {s["span_id"]: s["name"] for s in trace["spans"]}
        try:
            report, problems = parse_report(data, trace_id=trace_id, spans=names), ()
        except ReportError as err:
            problems = tuple(err.problems)
    return _result(
        trace_id, agent.model, started, report,
        status="reported" if report else "invalid_report", steps=1,
        report_attempts=int(call is not None), cost=summarize([completion]),
        problems=problems, models=Counter([completion.model]),
    )  # fmt: skip


def single_call(agent: AgentConfig, new_client: Callable[[], LLMClient]) -> Investigate:
    async def run(trace: Mapping[str, Any], trace_id: str) -> Investigation:
        async with new_client() as client:
            return await ask(client, agent, trace, trace_id)

    def investigate(job: Job, out: Path) -> str | None:
        try:
            trace = read_trace(QueryClient(job.query_url), job.trace_id)
        except ToolError as err:
            return f"cannot read the trace: {err}"
        result = asyncio.run(run(trace, job.trace_id))
        out.write_text(dumps(result), encoding="utf-8")
        return None

    return investigate


def llm_settings(agent: AgentConfig) -> LLMSettings:
    """The run's frozen settings, whatever the environment says by now (keys excepted)."""
    return LLMSettings(
        provider=agent.provider,  # type: ignore[arg-type]
        model=agent.model,
        timeout_s=agent.timeout_s,
        max_attempts=agent.max_attempts,
        total_timeout_s=agent.total_timeout_s,
        fallbacks=agent.fallbacks,
    )
