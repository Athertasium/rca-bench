import copy
import json
from typing import Any

import jsonschema
import pytest

from rca_agent import schema as schema_module
from rca_agent.report import (
    REPORT_TOOL_NAME,
    Category,
    RcaReport,
    ReportError,
    parse_report,
    parse_report_schema_only,
    report_tool_schema,
)

TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
S1, S2, S3, S4 = "00f067aa0ba902b7", "53995c3f42cd8ad8", "a2fb4a1d1a96d312", "1111111111111111"
SPANS = {S1: "rag-qa ask", S2: "rag.retrieve", S3: "SELECT rag_qa.chunks"}

REPORT: dict[str, Any] = {
    "trace_id": TRACE,
    "root_cause": "The deploy raised RAG_MIN_SCORE to 0.9, so retrieval returns no context.",
    "top3": [
        {
            "category": "misconfiguration",
            "culprit": {
                "span_name": "rag.retrieve",
                "span_id": S2,
                "file": "apps/rag-qa/src/rca_rag_qa/config.py",
                "symbol": "Settings",
                "config_key": "RAG_MIN_SCORE",
                "commit": "7d96d22",
            },
            "statement": "min_score 0.9 filters out every candidate chunk",
            "span_ids": [S2],
            "confidence": 0.8,
        },
        {
            "category": "empty_retrieval",
            "culprit": {"span_name": "SELECT rag_qa.chunks"},
            "statement": "the index might be empty",
            "span_ids": [S3],
            "confidence": 0.15,
        },
    ],
    "evidence": [
        {"claim": "rag.retrieve kept 0 of 3 candidates (rag.min_score=0.9)", "span_ids": [S2]},
        {"claim": "the answer cites warranty#0, which was never retrieved", "span_ids": [S1, S2]},
    ],
    "suggested_fix": "Revert RAG_MIN_SCORE to 0.2 in rca_rag_qa/config.py.",
}


def _report(**changes: Any) -> dict[str, Any]:
    data = copy.deepcopy(REPORT)
    data.update(changes)
    return data


def _problems(data: Any, spans: dict[str, str] | None = SPANS) -> tuple[str, ...]:
    with pytest.raises(ReportError) as exc:
        if spans is None:
            parse_report_schema_only(data)
        else:
            parse_report(data, trace_id=TRACE, spans=spans)
    return exc.value.problems


# --- valid reports ---------------------------------------------------------------------


def test_valid_report_parses() -> None:
    report = parse_report(REPORT, trace_id=TRACE, spans=SPANS)
    assert isinstance(report, RcaReport)
    assert report.category is Category.MISCONFIGURATION and report.confidence == 0.8
    assert report.culprit == report.top3[0].culprit
    assert report.culprit.config_key == "RAG_MIN_SCORE"
    assert report.cited_span_ids() == {S1, S2, S3}
    dumped = report.model_dump(mode="json", exclude_none=True)
    assert dumped["category"] == "misconfiguration" and dumped["confidence"] == 0.8  # derived
    assert dumped["top3"][1]["culprit"] == {"span_name": "SELECT rag_qa.chunks"}


def test_ids_are_normalised_and_deduplicated() -> None:
    data = _report(trace_id=TRACE.upper())
    data["evidence"][0]["span_ids"] = [S2.upper(), S2, f" {S2}"]
    data["top3"][0]["culprit"]["commit"] = "7D96D22"
    report = parse_report(data, trace_id=TRACE, spans={k.upper(): v for k, v in SPANS.items()})
    assert report.trace_id == TRACE and report.evidence[0].span_ids == (S2,)
    assert report.culprit.commit == "7d96d22"


def test_schema_only_parsing_skips_the_trace_checks() -> None:
    data = _report()
    data["evidence"][0]["span_ids"] = [S4]
    data["top3"][1]["culprit"] = {"span_name": "anything"}
    assert parse_report_schema_only(data).evidence[0].span_ids == (S4,)


def test_round_trip_through_json() -> None:
    report = parse_report(REPORT, trace_id=TRACE, spans=SPANS)
    stored = report.model_dump(mode="json", exclude={"category", "confidence"})
    assert parse_report(json.loads(json.dumps(stored)), trace_id=TRACE, spans=SPANS) == report


def test_derived_fields_cannot_be_submitted() -> None:
    problems = _problems(_report(category="timeout", confidence=0.1))
    assert sorted(problems) == [
        "category: Extra inputs are not permitted",
        "confidence: Extra inputs are not permitted",
    ]


# --- every claim must cite spans of the trace -------------------------------------------


def test_claims_without_span_ids_are_rejected() -> None:
    data = _report()
    data["evidence"][1]["span_ids"] = []
    data["top3"][1]["span_ids"] = []
    problems = _problems(data)
    assert any(p.startswith("evidence.1.span_ids:") for p in problems)
    assert any(p.startswith("top3.1.span_ids:") for p in problems)
    del data["evidence"][0]["span_ids"]
    assert any(p.startswith("evidence.0.span_ids:") for p in _problems(data))


def test_report_needs_evidence() -> None:
    assert any(p.startswith("evidence:") for p in _problems(_report(evidence=[])))


@pytest.mark.parametrize(
    "bad",
    ["xyz", "00f067aa0ba902", "0000000000000000", "00f067aa0ba902b7aa", f"{S1}\nx", 7],
)
def test_malformed_span_ids_are_rejected(bad: object) -> None:
    data = _report()
    data["evidence"][0]["span_ids"] = [bad]
    problems = _problems(data, spans=None)
    assert any(p.startswith("evidence.0.span_ids.0:") for p in problems), problems


def test_span_ids_must_be_a_list() -> None:
    data = _report()
    data["evidence"][0]["span_ids"] = S2  # a bare id, not a list
    assert any(p.startswith("evidence.0.span_ids:") for p in _problems(data))


def test_pattern_errors_show_the_bad_value() -> None:
    data = _report()
    data["evidence"][0]["span_ids"] = ["xyz"]
    assert "(got 'xyz')" in _problems(data)[0]


def test_span_ids_not_in_the_trace_are_rejected_all_at_once() -> None:
    data = _report()
    data["evidence"][0]["span_ids"] = [S2, S4]
    data["top3"][1]["span_ids"] = ["2222222222222222"]
    data["top3"][0]["culprit"]["span_id"] = "3333333333333333"
    data["top3"][0]["culprit"]["span_name"] = "rag-qa ask"  # exists, so span name is fine
    hint = "(cite only span ids returned by the trace tools)"
    assert sorted(_problems(data)) == [
        f"evidence.0.span_ids: not spans of trace {TRACE}: {S4} {hint}",
        f"top3.0.culprit.span_id: not spans of trace {TRACE}: 3333333333333333 {hint}",
        f"top3.1.span_ids: not spans of trace {TRACE}: 2222222222222222 {hint}",
    ]  # no follow-on "top3 should have at least 1 item" noise


def test_culprit_span_names_must_exist_and_match_the_cited_span() -> None:
    data = _report()
    data["top3"][1]["culprit"] = {"span_name": "invented span"}
    assert _problems(data) == (
        "top3.1.culprit.span_name: no span named 'invented span' in the trace "
        "(cite only span ids returned by the trace tools)",
    )
    data = _report()
    data["top3"][0]["culprit"]["span_name"] = "rag-qa ask"  # a real span, but not S2
    assert _problems(data) == (
        f"top3.0.culprit.span_name: span {S2} is named 'rag.retrieve', not 'rag-qa ask'",
    )


def test_an_empty_trace_accepts_no_citation() -> None:
    assert len(_problems(REPORT, spans={})) >= 3


def test_a_report_about_another_trace_is_rejected() -> None:
    problems = _problems(_report(trace_id="5" * 32))
    assert any(p.startswith("trace_id:") and "expected" in p for p in problems)


# --- hypotheses ---------------------------------------------------------------------------


def _hypotheses(n: int, confidence: float = 0.1) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        h = copy.deepcopy(REPORT["top3"][1])
        h["culprit"] = {"file": f"apps/x{i}.py"}
        h["confidence"] = confidence
        out.append(h)
    return out


def test_top3_bounds_and_order() -> None:
    assert any(p.startswith("top3:") for p in _problems(_report(top3=[])))
    assert any(p.startswith("top3:") for p in _problems(_report(top3=_hypotheses(4))))
    data = _report()
    data["top3"][1]["confidence"] = 0.9  # ranked below a less likely hypothesis
    assert any("ordered by confidence" in p for p in _problems(data))


def test_too_many_hypotheses_is_reported_even_when_one_is_invalid() -> None:
    four = _hypotheses(4)
    four[2]["span_ids"] = []  # an item error must not hide the length error
    assert "top3: top3 has 4 hypotheses; give at most 3" in _problems(_report(top3=four))


def test_ranking_errors_are_reported_with_other_field_errors() -> None:
    data = _report(root_cause=" ")
    data["top3"][1]["confidence"] = 0.9
    problems = _problems(data)
    assert any(p.startswith("root_cause") for p in problems)
    assert any("ordered by confidence" in p for p in problems)


def test_duplicate_hypotheses_are_rejected() -> None:
    data = _report()
    data["top3"][1] = copy.deepcopy(data["top3"][0])
    data["top3"][1]["confidence"] = 0.1
    assert any("duplicate" in p for p in _problems(data))


@pytest.mark.parametrize(
    ("culprit", "fragment"),
    [
        ({}, "at least one"),
        ({"symbol": "Settings"}, "needs a file"),
        ({"file": "../etc/passwd"}, "repo-relative"),
        ({"file": "C:\\x.py"}, "repo-relative"),
        ({"file": "/abs.py"}, "repo-relative"),
        ({"file": "."}, "repo-relative"),
        ({"file": "a" * 600}, "file"),
        ({"config_key": "min score"}, "env var"),
        ({"config_key": "1ABC"}, "env var"),
        ({"commit": "xyz1234"}, "commit"),
        ({"span_name": "a", "bogus": 1}, "bogus"),
    ],
)
def test_invalid_culprits(culprit: dict[str, Any], fragment: str) -> None:
    data = _report()
    data["top3"][1]["culprit"] = culprit
    problems = _problems(data, spans=None)
    assert any(p.startswith("top3.1.culprit") and fragment in p for p in problems), problems


def test_categories_and_text_limits() -> None:
    data = _report()
    data["top3"][1]["category"] = "cosmic_rays"
    assert any(p.startswith("top3.1.category") for p in _problems(data))
    assert any(p.startswith("root_cause") for p in _problems(_report(root_cause="  ")))
    data = _report()
    data["top3"][0]["confidence"] = 1.5
    assert any(p.startswith("top3.0.confidence") for p in _problems(data))
    assert any(p.startswith("suggested_fix") for p in _problems(_report(suggested_fix="x" * 5000)))
    other = {**REPORT["top3"][1], "category": "other"}
    assert parse_report(_report(top3=[other]), trace_id=TRACE, spans=SPANS).category == "other"


def test_report_error_message_lists_every_problem() -> None:
    with pytest.raises(ReportError) as exc:
        parse_report_schema_only({"trace_id": "nope"})
    message = str(exc.value)
    assert message.startswith("invalid RCA report:") and all(
        p in message for p in exc.value.problems
    )
    with pytest.raises(ReportError, match="must be a JSON object"):
        parse_report(["not", "a", "dict"], trace_id=TRACE, spans=SPANS)


# --- tool schema ----------------------------------------------------------------------------


def test_tool_schema_is_a_valid_self_contained_json_schema() -> None:
    schema = report_tool_schema()
    assert REPORT_TOOL_NAME == "submit_report"
    jsonschema.Draft202012Validator.check_schema(schema)
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text  # inlined for tool-calling APIs
    assert schema["type"] == "object" and "ordered by confidence" in schema["description"]
    assert set(schema["required"]) == {
        "trace_id",
        "root_cause",
        "top3",
        "evidence",
        "suggested_fix",
    }
    assert "category" not in schema["properties"]  # derived, not submitted
    top3 = schema["properties"]["top3"]["items"]["properties"]
    assert set(top3["category"]["enum"]) == {c.value for c in Category}
    span_ids = schema["properties"]["evidence"]["items"]["properties"]["span_ids"]
    assert (span_ids["type"], span_ids["minItems"], span_ids["maxItems"]) == ("array", 1, 20)
    assert span_ids["items"]["pattern"] == "^[0-9a-f]{16}$"
    assert "minLength" not in span_ids  # string keywords on an array would be meaningless
    assert (schema["properties"]["top3"]["minItems"], schema["properties"]["top3"]["maxItems"]) == (
        1,
        3,
    )
    assert schema["properties"]["trace_id"]["pattern"] == "^[0-9a-f]{32}$"
    jsonschema.validate(REPORT, schema)  # what the agent is asked for is what we accept
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(_report(evidence=[]), schema)


def test_inline_keeps_properties_named_title_and_rejects_cycles() -> None:
    schema: dict[str, Any] = {
        "title": "Root",
        "properties": {"title": {"title": "Title", "type": "string"}, "n": {"$ref": "#/$defs/N"}},
        "$defs": {"N": {"title": "N", "type": "integer"}},
    }
    assert schema_module._inline(schema, schema["$defs"]) == {
        "properties": {"title": {"type": "string"}, "n": {"type": "integer"}}
    }
    loop: dict[str, Any] = {"A": {"properties": {"a": {"$ref": "#/$defs/A"}}}}
    with pytest.raises(ValueError, match="recursive schema reference A -> A"):
        schema_module._inline({"$ref": "#/$defs/A"}, loop)


def test_confidences_are_probabilities_of_competing_causes() -> None:
    data = _report()
    data["top3"][1]["confidence"] = 0.2  # with 0.8: exactly 1
    parse_report(data, trace_id=TRACE, spans=SPANS)
    data["top3"][1]["confidence"] = 0.5
    assert any("sum to 1.30, must be at most 1" in p for p in _problems(data))
