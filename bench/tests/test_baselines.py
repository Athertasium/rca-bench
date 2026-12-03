from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from rca_agent.tools.base import ToolError
from rca_agent.tools.traces import QueryClient
from rca_bench import baselines, cli, config, results, runner, scoring, stack, stores
from rca_bench.errors import BenchError
from rca_bench.investigate import Job
from rca_llm import (
    FakeProvider,
    LLMClient,
    LLMSettings,
    PermanentError,
    PriceTable,
    ProviderResponse,
    TextBlock,
    ToolUseBlock,
    Usage,
)

TRACE = "ab" * 16
MODEL = "claude-sonnet-5-5"
AGENT = config.agent_config(
    LLMSettings(provider="fake", model=MODEL), model=None, max_steps=20, max_tokens=1000,
    max_output_tokens=100, temperature=None,
)  # fmt: skip


def span(n: int, depth: int, status: str = "unset", **extra: Any) -> dict[str, Any]:
    base = {
        "trace_id": TRACE, "span_id": f"{n:016x}", "name": f"s{n}", "depth": depth,
        "status_code": status, "status_message": None, "start_ns": 0, "end_ns": n * 10**6,
        "facts": {},
        "attributes": {}, "events": [],
    }  # fmt: skip
    return base | extra


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        ({"http_status_code": 429}, "rate_limit"),
        ({"exception_type": "APITimeoutError"}, "timeout"),
        ({"http_status_code": 503}, "dependency_outage"),
        ({"error_type": "ECONNREFUSED"}, "dependency_outage"),
        ({"http_status_code": 404}, "misconfiguration"),
        ({"exception_type": "ValidationError"}, "broken_tool_schema"),
        ({"exception_type": "KeyError"}, "bad_deploy"),
    ],
)
def test_category(facts: dict[str, Any], expected: str) -> None:
    assert baselines.category(span(1, 0, facts=facts)) == expected


def test_heuristic_blames_the_deepest_errored_span() -> None:
    facts = {"code_filepath": "a/b.py", "code_function": "f", "http_status_code": 429}
    spans = [
        span(1, 0, "error"),
        span(2, 1, "error"),
        span(3, 2, "error", name="GET"),
        span(4, 2, "error", name="GET", facts=facts),  # later attempt of the same call
        span(5, 3),
    ]
    report = baselines.heuristic_report(TRACE, spans)
    assert [h.culprit.span_name for h in report.top3] == ["GET", "s2", "s1"]
    first = report.top3[0]
    assert (first.culprit.span_id, first.culprit.file, first.culprit.symbol) == (
        f"{4:016x}", "a/b.py", "f",
    )  # fmt: skip
    assert first.category == "rate_limit"


def test_heuristic_has_no_idea_without_errors() -> None:
    spans = [span(1, 0, facts={"code_filepath": "C:\\x.py"}), span(2, 1)]
    report = baselines.heuristic_report(TRACE, spans)
    assert report.category == "other" and report.confidence == 0
    assert report.culprit.file is None  # not a repo-relative path


class Api:
    """A query API with two pages of logs."""

    def __init__(self) -> None:
        self.spans = [span(1, 0, attributes={"k": "v"}), span(2, 1, "error")]
        self.omitted = 0

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if path.endswith("/logs"):
            first = not (params or {}).get("cursor")
            return {"items": [{"body": "one" if first else "two", "span_id": None}],
                    "next_cursor": "c" if first else None}  # fmt: skip
        if "/spans/" in path:
            return {"resource_attributes": {"service.version": "1.0"}}
        tree = {"trace": {"root_span_id": self.spans[0]["span_id"]}} if self.spans else {}
        return {**tree, "spans": self.spans, "omitted_spans": self.omitted}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Api:
    fake = Api()
    monkeypatch.setattr(QueryClient, "get", lambda _self, path, params=None: fake.get(path, params))
    return fake


JOB = Job(TRACE, "http://127.0.0.1:1", Path("repo"))


def test_heuristic_result(api: Api, tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    assert baselines.heuristic(JOB, out) is None
    data = json.loads(out.read_text(encoding="utf-8"))
    assert (data["status"], data["steps"], data["cost"]["cost_usd"]) == ("reported", 0, 0)
    assert data["models"] == {}
    api.spans = []
    assert baselines.heuristic(JOB, out) == "the trace is empty or not complete"


def test_unreadable_trace_is_a_problem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_: Any) -> Any:
        raise ToolError("down")

    monkeypatch.setattr(QueryClient, "get", down)
    investigate = baselines.single_call(AGENT, lambda: pytest.fail("no call expected"))
    for method in (baselines.heuristic, investigate):
        problem = method(JOB, tmp_path / "r.json")
        assert problem is not None and "down" in problem


def test_raw_trace_holds_everything(api: Api) -> None:
    trace = baselines.read_trace(QueryClient("http://x"), TRACE)
    text = baselines.raw_trace(trace)
    for part in ('"service.version":"1.0"', '"k":"v"', '"one"', '"two"', f"{2:016x}"):
        assert part in text
    assert "more characters" not in text
    assert '"duration_ms":2.0' in text and "end_ns" not in text
    api.omitted = 1
    with pytest.raises(BenchError, match="not complete"):
        baselines.read_trace(QueryClient("http://x"), TRACE)


def test_long_traces_are_cut_not_dropped() -> None:
    spans = [span(n, 0, attributes={"prompt": "x" * 3000}) for n in range(100)]
    text = baselines.raw_trace({"resource": {}, "spans": spans, "logs": []})
    assert len(text) <= baselines.MAX_TRACE_CHARS
    assert "2000 more characters" in text and f"{99:016x}" in text
    many = [span(n, 0) for n in range(5000)]
    with pytest.raises(BenchError, match="does not fit"):
        baselines.raw_trace({"resource": {}, "spans": many, "logs": []})


def report(span_id: str = f"{2:016x}") -> dict[str, Any]:
    return {
        "root_cause": "r",
        "top3": [{"category": "timeout", "culprit": {"span_id": span_id}, "statement": "s",
                  "span_ids": [span_id], "confidence": 0.9}],
        "evidence": [{"claim": "c", "span_ids": [span_id]}],
        "suggested_fix": "f",
    }  # fmt: skip


def answer(api: Api, tmp_path: Path, item: ProviderResponse | Exception) -> dict[str, Any]:
    provider = FakeProvider([item])
    investigate = baselines.single_call(AGENT, lambda: LLMClient(provider, PriceTable.default()))
    out = tmp_path / "r.json"
    assert investigate(JOB, out) is None
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return data


def said(*content: Any) -> ProviderResponse:
    return ProviderResponse(MODEL, content, "tool_use", Usage(1000, 100))


def test_single_call_reports(api: Api, tmp_path: Path) -> None:
    data = answer(api, tmp_path, said(ToolUseBlock("1", "submit_report", report())))
    assert (data["status"], data["steps"], data["models"]) == ("reported", 1, {MODEL: 1})
    assert data["report"]["category"] == "timeout"
    assert data["cost"]["cost_usd"] == pytest.approx(0.003)


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        (ToolUseBlock("1", "submit_report", report("f" * 16)), "not spans of trace"),
        (TextBlock("It timed out."), "no report"),
    ],
)
def test_single_call_gets_no_second_chance(
    api: Api, tmp_path: Path, content: Any, problem: str
) -> None:
    data = answer(api, tmp_path, said(content))
    assert data["status"] == "invalid_report" and data["cost"]["cost_usd"] > 0
    assert problem in " ".join(data["problems"])


def test_single_call_llm_error_is_retried_later(api: Api, tmp_path: Path) -> None:
    data = answer(api, tmp_path, PermanentError("quota"))
    assert data["status"] == "llm_error" and "quota" in data["error"]
    assert not results.counts_as_try(data)


def test_frozen_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = config.new_run(["f"], 1, AGENT)
    home = baselines.freeze(tmp_path, run, baselines.SINGLE_CALL)
    assert baselines.freeze(tmp_path, run, baselines.SINGLE_CALL) == home
    monkeypatch.setattr(baselines, "agent_code_hash", lambda: "other")
    with pytest.raises(BenchError, match="other code"):
        baselines.freeze(tmp_path, run, baselines.SINGLE_CALL)
    settings = baselines.llm_settings(AGENT)
    assert (settings.provider, settings.model) == ("fake", MODEL)


# --- the command --------------------------------------------------------------------------

FAULT = "rag-chat-timeout"
TRUTH = {
    "fault_id": FAULT, "repeat": 1, "app": "rag-qa", "scenario": "s", "category": "timeout",
    "accepted_categories": ["timeout"], "root_cause": "slow", "culprits": [{"span": "s2"}],
    "decoys": [], "outcome": "failed", "silent": False, "repo": {"fault_commit": None},
    "trace_id": TRACE, "valid": True,
}  # fmt: skip


@pytest.fixture
def run_dir(
    tmp_path: Path, api: Api, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Path, list[list[str]]]]:
    from contextlib import nullcontext

    api.spans[1]["facts"] = {"exception_type": "ReadTimeout"}
    config.save_run(tmp_path, config.new_run([FAULT], 1, AGENT))
    exposed: list[list[str]] = []
    monkeypatch.setattr(stores, "exclusive", lambda *_: nullcontext())
    monkeypatch.setattr(stores, "exists", lambda *_: True)
    monkeypatch.setattr(stores, "create", lambda _admin, name: f"url/{name}")
    monkeypatch.setattr(stores, "drop", lambda *_: None)
    monkeypatch.setattr(stores, "expose", lambda _s, _v, ids: exposed.append(list(ids)))
    monkeypatch.setattr(
        stores, "read_spans", lambda *_: {TRACE: {f"{n:016x}": f"s{n}" for n in (1, 2)}}
    )
    monkeypatch.setattr(stack, "query_api", lambda *_: nullcontext("http://query"))
    yield tmp_path, exposed


def test_baseline_command(
    run_dir: tuple[Path, list[list[str]]], capsys: pytest.CaptureFixture[str]
) -> None:
    out, exposed = run_dir
    argv = ["baseline", str(out), "heuristic"]
    assert cli.main(argv) == 2  # nothing injected
    config.write_json(out / runner.INJECT / "ground_truth.json", {"runs": [TRUTH]})
    (out / runner.INJECT / runner.INJECTED).write_text("")
    assert cli.main(argv) == 0
    assert exposed == [[TRACE]]  # no healthy traces, only its own
    assert cli.main(["score", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "--- heuristic" in printed and "free routes" not in printed.split("--- heuristic")[1]
    home = baselines.directory(out, "heuristic")
    score = json.loads((home / scoring.SCORE).read_text(encoding="utf-8"))
    assert score["overall"]["top1"] == 1 and score["method"] == "heuristic"
    # the agent has not answered: there is nothing to compare yet
    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["no_answers_yet"] == ["agent"]
    assert comparison["answered"] == {"heuristic": 1}


def test_single_call_command_pauses_on_llm_errors(
    run_dir: tuple[Path, list[list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    out, _ = run_dir
    config.write_json(out / runner.INJECT / "ground_truth.json", {"runs": [TRUTH]})
    (out / runner.INJECT / runner.INJECTED).write_text("")
    script: list[Any] = [
        PermanentError("quota"),
        said(ToolUseBlock("1", "submit_report", report())),
    ]
    client = FakeProvider(script)
    monkeypatch.setattr(cli, "build_client", lambda _s: LLMClient(client, PriceTable.default()))
    argv = ["baseline", str(out), "single-call"]
    assert cli.main(argv) == cli.EXIT_PAUSED
    assert cli.main(argv) == 0


def test_compare_uses_common_investigations() -> None:
    def rows(*pairs: tuple[str, bool]) -> dict[str, Any]:
        return {"rows": [
            {"fault_id": f, "repeat": 1, "top1": hit, "top3": hit, "top1_category": hit,
             "top1_culprit": hit, "top1_decoy": False, "top1_wrong_commit": False,
             "tuned_on": f == "tuned", "silent": False, "decoys": False, "cost_usd": 1.0,
             "priced_as_usd": None, "duration_s": 1.0}
            for f, hit in pairs
        ]}  # fmt: skip

    found = scoring.compare(
        {"agent": rows(("a", True), ("tuned", True), ("extra", False)),
         "heuristic": rows(("a", False), ("tuned", True))}
    )  # fmt: skip
    assert found["investigations"] == 2
    assert found["methods"]["agent"]["all"]["top1"] == 1
    assert found["methods"]["heuristic"]["held_out"]["top1"] == 0
    assert "same 2 investigations" in scoring.comparison_text(found)
