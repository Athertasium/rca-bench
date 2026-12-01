"""The RCA report: what the agent concludes, with every claim citing span ids.

    RcaReport (what the agent submits)
      trace_id        the investigated trace
      root_cause      the conclusion in a sentence or two
      top3[]          1-3 hypotheses, most likely first: category, culprit, statement,
                      span_ids, confidence
      evidence[]      >= 1 claims, each citing >= 1 span id
      suggested_fix
    derived: category, confidence and culprit of the report = those of top3[0]

A culprit names where the cause is: span (id/name), file (repo-relative), symbol,
config key (env var) and/or commit SHA - the fields the scorer matches against ground
truth (same vocabulary as the fault catalog).

`parse_report(data, trace_id=..., spans={span_id: name})` is fail-closed: every cited span
id must be a span of the investigated trace, and a culprit's span name must be one of its
span names (the name of the cited span, when both are given). All problems are listed at
once as `location: message` lines, so the agent can be asked to fix its report.
`parse_report_schema_only` skips the trace checks (for stored reports).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Collection, Mapping
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any, Self

from annotated_types import Len
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    computed_field,
    field_validator,
    model_validator,
)

REPORT_TOOL_NAME = "submit_report"
MAX_TEXT = 2000
MAX_CLAIM = 1000
MAX_NAME = 200
MAX_CITED = 20
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TRACE_HINT = "cite only span ids returned by the trace tools"


class Category(StrEnum):
    BROKEN_TOOL_SCHEMA = "broken_tool_schema"
    EMPTY_RETRIEVAL = "empty_retrieval"
    TIMEOUT = "timeout"
    PROMPT_REGRESSION = "prompt_regression"
    RATE_LIMIT = "rate_limit"
    MISCONFIGURATION = "misconfiguration"
    BAD_DEPLOY = "bad_deploy"
    DEPENDENCY_OUTAGE = "dependency_outage"
    OTHER = "other"


class ReportError(ValueError):
    """The report is invalid; `problems` are `location: message` lines for the agent."""

    def __init__(self, problems: Collection[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("invalid RCA report:\n" + "\n".join(f"  {p}" for p in self.problems))


def _lower(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def _not_zero(value: str) -> str:
    if not value.strip("0"):
        raise ValueError("an all-zero id is not valid")
    return value


def _dedupe(value: Any) -> Any:
    """Cited ids in order, each once (lists/tuples only; anything else is left to fail)."""
    if isinstance(value, list | tuple):
        return tuple(dict.fromkeys(_lower(v) for v in value))
    return value


# Constraints come BEFORE the before-validators: that keeps them in the JSON schema the
# model sees (pattern / minItems / maxItems); a before-validator still runs first.
SpanId = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{16}$"),
    AfterValidator(_not_zero),
    BeforeValidator(_lower),
]
TraceId = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{32}$"),
    AfterValidator(_not_zero),
    BeforeValidator(_lower),
]
CommitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{7,40}$"), BeforeValidator(_lower)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT)]
Claim = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CLAIM)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_NAME)]
Confidence = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


def _at_most_three(value: Any) -> Any:
    """Checked before the items: pydantic reports no length error once an item fails."""
    if isinstance(value, list | tuple) and len(value) > 3:
        raise ValueError(f"top3 has {len(value)} hypotheses; give at most 3")
    return value


Citations = Annotated[tuple[SpanId, ...], Len(1, MAX_CITED), BeforeValidator(_dedupe)]
Ranked = Annotated[tuple["Hypothesis", ...], Len(1, 3), BeforeValidator(_at_most_three)]


def _trace_spans(info: ValidationInfo) -> Mapping[str, str] | None:
    spans: Mapping[str, str] | None = (info.context or {}).get("spans")
    return spans


def _check_in_trace(span_ids: Collection[str], info: ValidationInfo) -> None:
    """With a trace in the validation context, every cited id must be one of its spans."""
    spans = _trace_spans(info)
    if spans is None:
        return
    unknown = [s for s in span_ids if s not in spans]
    if unknown:
        trace = (info.context or {}).get("trace_id") or "the investigated trace"
        raise ValueError(f"not spans of trace {trace}: {', '.join(unknown)} ({_TRACE_HINT})")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Culprit(_Frozen):
    """Where the root cause is. Set every field you can support with evidence."""

    span_id: SpanId | None = Field(default=None, description="id of the span where it shows")
    span_name: Name | None = Field(default=None, description="name of that span")
    file: str | None = Field(
        default=None, max_length=500, description="repo-relative path, forward slashes"
    )
    symbol: Name | None = Field(default=None, description="function/class/constant in file")
    config_key: str | None = Field(
        default=None, max_length=MAX_NAME, description="environment variable name"
    )
    commit: CommitSha | None = Field(default=None, description="SHA of the commit at fault")

    @field_validator("file")
    @classmethod
    def _repo_relative(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value)
        if (
            value in ("", ".")
            or "\\" in value
            or ":" in value
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != value
        ):
            raise ValueError(f"file must be a normalized repo-relative POSIX path: {value!r}")
        return value

    @field_validator("config_key")
    @classmethod
    def _env_name(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_NAME.fullmatch(value):
            raise ValueError(f"config_key must look like an env var: {value!r}")
        return value

    @field_validator("span_id")
    @classmethod
    def _span_in_trace(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None:
            _check_in_trace([value], info)
        return value

    @field_validator("span_name")
    @classmethod
    def _name_in_trace(cls, value: str | None, info: ValidationInfo) -> str | None:
        spans = _trace_spans(info)
        if value is None or spans is None:
            return value
        if value not in set(spans.values()):
            raise ValueError(f"no span named {value!r} in the trace ({_TRACE_HINT})")
        span_id = info.data.get("span_id")
        if span_id is not None and spans.get(span_id) not in (None, value):
            raise ValueError(f"span {span_id} is named {spans[span_id]!r}, not {value!r}")
        return value

    @model_validator(mode="after")
    def _locates_something(self) -> Self:
        if self.symbol and not self.file:
            raise ValueError("culprit symbol needs a file")
        fields = (self.span_id, self.span_name, self.file, self.config_key, self.commit)
        if not any(fields):
            raise ValueError(
                "culprit needs at least one of span_id, span_name, file, config_key, commit"
            )
        return self


class Evidence(_Frozen):
    """One observation, with the spans that show it."""

    claim: Claim
    span_ids: Citations

    @field_validator("span_ids")
    @classmethod
    def _cited_spans_exist(cls, value: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        _check_in_trace(value, info)
        return value


class Hypothesis(_Frozen):
    """A candidate root cause."""

    category: Category
    culprit: Culprit
    statement: Claim
    span_ids: Citations
    confidence: Confidence

    @field_validator("span_ids")
    @classmethod
    def _cited_spans_exist(cls, value: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        _check_in_trace(value, info)
        return value


class RcaReport(_Frozen):
    """Root-cause analysis of one trace. Rules: every evidence claim and every hypothesis
    cites >= 1 span id of the investigated trace; a culprit's span_name must be a span of
    that trace; top3 holds 1-3 distinct hypotheses, ordered by confidence (most likely
    first) - the first one is the report's answer."""

    trace_id: TraceId
    root_cause: Text
    top3: Ranked
    evidence: tuple[Evidence, ...] = Field(min_length=1, max_length=30)
    suggested_fix: Text

    @field_validator("trace_id")
    @classmethod
    def _the_investigated_trace(cls, value: str, info: ValidationInfo) -> str:
        expected = (info.context or {}).get("trace_id")
        if expected and value != expected:
            raise ValueError(f"report is about trace {value}, expected {expected}")
        return value

    @field_validator("top3")
    @classmethod
    def _ranked(cls, value: tuple[Hypothesis, ...]) -> tuple[Hypothesis, ...]:
        confidences = [h.confidence for h in value]
        if confidences != sorted(confidences, reverse=True):
            raise ValueError(
                f"top3 must be ordered by confidence, most likely first: {confidences}"
            )
        keys = [(h.category, h.culprit) for h in value]
        if len(set(keys)) != len(keys):
            raise ValueError("top3 has duplicate hypotheses (same category and culprit)")
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def category(self) -> Category:
        return self.top3[0].category

    @computed_field  # type: ignore[prop-decorator]
    @property
    def confidence(self) -> float:
        return self.top3[0].confidence

    @property
    def culprit(self) -> Culprit:
        return self.top3[0].culprit

    def cited_span_ids(self) -> set[str]:
        """Every span id the report cites (evidence, hypotheses and culprits)."""
        ids = {s for e in self.evidence for s in e.span_ids}
        ids |= {s for h in self.top3 for s in h.span_ids}
        ids |= {h.culprit.span_id for h in self.top3 if h.culprit.span_id}
        return ids


def _problems(err: ValidationError) -> list[str]:
    """`location: message` lines. A list whose items failed also reports "should have at
    least N items after validation" - a follow-on error that would only confuse the agent."""
    errors = err.errors(include_url=False)
    locs = [tuple(e["loc"]) for e in errors]
    lines = []
    for e, loc in zip(errors, locs, strict=True):
        follow_on = "at least" in e["msg"] and any(
            other[: len(loc)] == loc and len(other) > len(loc) for other in locs
        )
        if follow_on:
            continue
        msg = e["msg"].removeprefix("Value error, ")
        if e["type"] in ("string_pattern_mismatch", "string_type"):
            msg += f" (got {str(e.get('input'))[:60]!r})"
        lines.append(f"{'.'.join(str(p) for p in loc) or 'report'}: {msg}")
    return lines


def _validate(data: Any, context: dict[str, Any]) -> RcaReport:
    if not isinstance(data, Mapping):
        raise ReportError(["report: must be a JSON object"])
    try:
        return RcaReport.model_validate(dict(data), context=context)
    except ValidationError as err:
        raise ReportError(_problems(err)) from err


def parse_report(data: Any, *, trace_id: str, spans: Mapping[str, str]) -> RcaReport:
    """Validate a report about `trace_id`, whose spans are `{span_id: span_name}`."""
    known = {k.strip().lower(): v for k, v in spans.items()}
    return _validate(data, {"trace_id": trace_id.strip().lower(), "spans": known})


def parse_report_schema_only(data: Any) -> RcaReport:
    """Validate the shape only (no trace at hand): cited spans are not checked."""
    return _validate(data, {})


def _inline(node: Any, defs: Mapping[str, Any], stack: tuple[str, ...] = ()) -> Any:
    """Replace `$ref`s by their definitions and drop schema titles (not property names)."""
    if isinstance(node, list):
        return [_inline(v, defs, stack) for v in node]
    if not isinstance(node, dict):
        return node
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        name = ref.removeprefix("#/$defs/")
        if name in stack:
            raise ValueError(f"recursive schema reference {' -> '.join((*stack, name))}")
        target = _inline(copy.deepcopy(defs[name]), defs, (*stack, name))
        extra = {k: _inline(v, defs, stack) for k, v in node.items() if k != "$ref"}
        return {**target, **extra}
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("$defs", "title"):
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _inline(sub, defs, stack) for name, sub in value.items()}
        else:
            out[key] = _inline(value, defs, stack)
    return out


def report_tool_schema() -> dict[str, Any]:
    """The report's JSON schema with every $ref inlined (input schema of a report tool)."""
    schema = RcaReport.model_json_schema(mode="validation")
    inlined: dict[str, Any] = _inline(schema, schema.get("$defs", {}))
    return inlined
