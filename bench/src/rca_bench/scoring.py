"""Score a run: root-cause accuracy, citations, cost, time, spread across repeats.

Denominator: every investigation of a valid fault run that has an answer. An answer
without a report (budget exhausted, invalid report, provider failure after MAX_TRIES, ...)
is a miss. Runs whose injection was invalid are left out and listed; pending ones make the
score incomplete.

Headline numbers are deterministic (`matching`). With a judge, half-right hypotheses are
also put to an LLM; that only changes the separate `judged_*` numbers.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

from pydantic import ValidationError

from rca_agent.report import Hypothesis
from rca_bench import matching, results
from rca_bench.config import write_json
from rca_bench.errors import BenchError
from rca_bench.judge import Judge
from rca_bench.matching import Spans
from rca_bench.results import Slot
from rca_llm import ModelPrice, Usage

SCORE = "score.json"
SPANS = "spans.json"
# The agent's prompt was iterated on these (step 4.6): reported apart from the others.
TUNED_ON = frozenset(
    {
        "rag-min-score-raised",
        "tool-fx-api-rate-limited",
        "tool-prompt-discourages-tools",
        "notes-wrong-chat-model",
        "notes-due-column-renamed",
    }
)
Row = dict[str, Any]
TraceSpans = Mapping[str, Spans]  # trace_id -> its spans


# --- spans --------------------------------------------------------------------------------


def load_spans(
    out: Path, trace_ids: Iterable[str], read: Callable[[Sequence[str]], TraceSpans] | None
) -> TraceSpans:
    """Span names per trace, kept in <out>/spans.json so a run can be scored after `clean`.
    Traces that cannot be read are missing: their citations count as unverified."""
    path = out / SPANS
    known: dict[str, Spans] = {}
    if path.exists():
        try:
            known = dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as err:
            raise BenchError(f"unreadable {path}: {err}") from err
    missing = sorted(set(trace_ids) - set(known))
    if missing and read is not None:
        found = {t: dict(s) for t, s in read(missing).items() if s}
        if found:
            known = {**known, **found}
            write_json(path, known)
    return known


# --- one investigation --------------------------------------------------------------------


def hypotheses(result: Mapping[str, Any]) -> list[Hypothesis]:
    if result["status"] != "reported":
        return []
    try:
        return [Hypothesis.model_validate(h) for h in result["report"]["top3"]]
    except (KeyError, TypeError, ValidationError) as err:
        raise BenchError(f"unreadable report of trace {result['trace_id']}: {err}") from err


def citations(result: Mapping[str, Any], spans: Spans | None) -> Row | None:
    """Cited span ids, and those that are not in the trace (None = trace not available)."""
    if result["status"] != "reported":
        return None
    report = result["report"]
    cited = {s for part in ("evidence", "top3") for x in report[part] for s in x["span_ids"]}
    cited |= {h["culprit"]["span_id"] for h in report["top3"] if h["culprit"].get("span_id")}
    unknown = None if spans is None else sorted(cited - set(spans))
    return {"cited": len(cited), "unknown": unknown}


def _billed(result: Mapping[str, Any]) -> float | None:
    cost = result["cost"]
    if cost.get("cost_usd") is None or cost.get("unpriced_calls"):
        return None
    return float(cost["cost_usd"])


def _priced(result: Mapping[str, Any], price: ModelPrice | None) -> float | None:
    usage = result["cost"].get("usage")
    if price is None or not usage:
        return None
    try:
        return price.cost(Usage(**usage))
    except TypeError as err:
        raise BenchError(f"unreadable usage of trace {result['trace_id']}: {err}") from err


def _sum(values: Iterable[float | None]) -> float | None:
    """Unknown if any part is."""
    known = list(values)
    return None if None in known else float(sum(v for v in known if v is not None))


def _effort(
    result: Mapping[str, Any], failed: Sequence[Mapping[str, Any]], price: ModelPrice | None
) -> Row:
    """What the answer took, unfinished tries included: they are part of its price. (Time
    leaves out tries that never got a model answer, e.g. while the quota was used up.)"""
    tries = [*failed, result]
    worked = [t for t in tries if t is result or results.counts_as_try(t)]
    return {
        "tries": len(worked),
        "cost_usd": _sum(_billed(t) for t in tries),
        "priced_as_usd": _sum(_priced(t, price) for t in worked),
        "duration_s": _sum(t.get("duration_s") for t in worked),
        "last_try_duration_s": result.get("duration_s"),
    }


def _judged_rank(
    truth: Mapping[str, Any],
    ranked: Sequence[Hypothesis],
    matches: Sequence[matching.Match],
    judge: Judge,
) -> tuple[int | None, list[Row]]:
    """The first rank that is right, also by the judge; and what the judge said."""
    log: list[Row] = []
    for rank, (hypothesis, found) in enumerate(zip(ranked, matches, strict=True), start=1):
        if found.hit:
            return rank, log
        if not found.near_miss:
            continue
        verdict = judge(truth, hypothesis)
        log.append({"rank": rank, **(vars(verdict) if verdict else {"same": None})})
        if verdict is not None and verdict.same:
            return rank, log
    return None, log


def _about(slot: Slot) -> Row:
    truth = slot.truth
    return {
        "fault_id": slot.fault_id,
        "repeat": slot.repeat,
        "app": truth["app"],
        "category": truth["category"],
        "outcome": truth["outcome"],
        "silent": truth["silent"],
        "decoys": bool(truth["decoys"]),
        "tuned_on": slot.fault_id in TUNED_ON,
    }


def score_slot(
    slot: Slot,
    result: Mapping[str, Any],
    spans: Spans | None,
    *,
    judge: Judge | None = None,
    price: ModelPrice | None = None,
) -> Row:
    ranked = hypotheses(result)
    matches = [matching.match(slot.truth, h, spans) for h in ranked]
    rank = next((i for i, m in enumerate(matches, start=1) if m.hit), None)
    row = _about(slot) | {
        "status": result["status"],
        "rank": rank,
        "top1": rank == 1,
        "top3": rank is not None,
        "top1_category": bool(matches and matches[0].category),
        "top1_culprit": bool(matches and matches[0].culprit),
        "top1_decoy": bool(matches and matches[0].decoy),
        "top1_wrong_commit": bool(matches and matches[0].wrong_commit),
        "hypotheses": [vars(m) | {"hit": m.hit} for m in matches],
        "citations": citations(result, spans),
        "report_attempts": result.get("report_attempts"),
        "steps": result.get("steps"),
        "models": result.get("models") or {},
        "answered_by": "+".join(sorted(result.get("models") or {})) or "none",
        **_effort(result, [r for r in slot.failed() if r != result], price),
    }
    if judge is None:
        return row
    judged, log = _judged_rank(slot.truth, ranked, matches, judge)
    return row | {"judged_top1": judged == 1, "judged_top3": judged is not None, "judge": log}


# --- aggregation --------------------------------------------------------------------------


def rate(rows: Sequence[Row], key: str) -> float | None:
    return mean(bool(r[key]) for r in rows) if rows else None


def amounts(values: Iterable[float | None]) -> Row:
    """Mean and median of the known values; `unknown` counts the others."""
    everything = list(values)
    known = [float(v) for v in everything if v is not None]
    return {
        "mean": mean(known) if known else None,
        "p50": median(known) if known else None,
        "total": sum(known) if known else None,
        "n": len(known),
        "unknown": len(everything) - len(known),
    }


def accuracy(rows: Sequence[Row]) -> Row:
    keys = ["top1", "top3", "top1_category", "top1_culprit", "top1_decoy", "top1_wrong_commit"]
    if rows and "judged_top1" in rows[0]:
        keys += ["judged_top1", "judged_top3"]
    faults = {r["fault_id"] for r in rows}
    return {"n": len(rows), "faults": len(faults), **{k: rate(rows, k) for k in keys}}


def _split(rows: Sequence[Row], key: str) -> dict[str, Row]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[str(row[key]).lower()].append(row)
    return {name: accuracy(group) for name, group in sorted(groups.items())}


def per_fault(rows: Sequence[Row]) -> dict[str, Row]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row["fault_id"]].append(row)
    return {
        fault: {
            "n": len(group),
            "top1": sum(r["top1"] for r in group),
            "top3": sum(r["top3"] for r in group),
            "statuses": dict(Counter(r["status"] for r in group)),
        }
        for fault, group in groups.items()
    }


def spread(rows: Sequence[Row]) -> Row:
    """How much the numbers move between repeats (sample standard deviation). Only faults
    answered in every repeat: different fault sets are not comparable."""
    seen: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        seen[row["fault_id"]].add(row["repeat"])
    wanted = {row["repeat"] for row in rows}
    rows = [r for r in rows if seen[r["fault_id"]] == wanted]
    by_repeat: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        by_repeat[row["repeat"]].append(row)
    repeats = {str(n): accuracy(group) for n, group in sorted(by_repeat.items())}

    def deviation(key: str) -> float | None:
        values = [r[key] for r in repeats.values()]
        return stdev(values) if len(values) > 1 else None

    faults = per_fault(rows)
    return {
        "faults_in_every_repeat": len(faults),
        "repeats": repeats,
        "top1_stdev": deviation("top1"),
        "top3_stdev": deviation("top3"),
        # right in some repeats, wrong in others
        "unstable_faults": [f for f, r in faults.items() if 0 < r["top1"] < r["n"]],
    }


def citation_summary(rows: Sequence[Row]) -> Row:
    cited = [r["citations"] for r in rows if r["citations"] is not None]
    checked = [c for c in cited if c["unknown"] is not None]
    attempts = [r["report_attempts"] for r in rows if r["report_attempts"]]
    return {
        "reports": len(cited),
        "unverified_reports": len(cited) - len(checked),
        "cited": sum(c["cited"] for c in checked),
        "not_in_trace": sum(len(c["unknown"]) for c in checked),
        "fully_valid_reports": sum(not c["unknown"] for c in checked),
        # the agent's validator sends bad reports back, so the first try is the telling one
        "first_submission_accepted": sum(
            r["status"] == "reported" and r["report_attempts"] == 1 for r in rows
        ),
        "submitted": len(attempts),
    }


def judge_summary(rows: Sequence[Row]) -> Row | None:
    if not rows or "judge" not in rows[0]:
        return None
    said = [entry["same"] for r in rows for entry in r["judge"]]
    return {"asked": len(said), "same": said.count(True), "unanswered": said.count(None)}


def summarize(rows: Sequence[Row]) -> Row:
    return {
        "overall": accuracy(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "groups": {
            key: _split(rows, key)
            for key in ("tuned_on", "app", "category", "outcome", "silent", "decoys", "answered_by")
        },
        "repeats": spread(rows),
        "per_fault": per_fault(rows),
        "citations": citation_summary(rows),
        "judge": judge_summary(rows),
        "cost_usd": amounts(r["cost_usd"] for r in rows),
        "priced_as_usd": amounts(r["priced_as_usd"] for r in rows),
        "duration_s": amounts(r["duration_s"] for r in rows),
        "steps": amounts(r["steps"] for r in rows),
        "model_calls": dict(sum((Counter(r["models"]) for r in rows), Counter[str]())),
        "answered_by": dict(Counter(r["answered_by"] for r in rows)),
    }


def score_run(
    planned: Sequence[Slot],
    spans: TraceSpans,
    *,
    judge: Judge | None = None,
    price: ModelPrice | None = None,
) -> Row:
    rows: list[Row] = []
    answers: list[Mapping[str, Any]] = []
    pending: list[str] = []
    for slot in planned:
        if not slot.truth["valid"]:
            continue
        result = slot.result()
        if result is None:
            pending.append(slot.label)
            continue
        answers.append(result)
        of_trace = spans.get(str(slot.truth["trace_id"]))
        rows.append(score_slot(slot, result, of_trace, judge=judge, price=price))
    valid = [s for s in planned if s.truth["valid"]]
    failed = [r for s in valid for r in s.failed() if r != s.result()]
    return {
        "version": 1,
        "complete": not pending,
        "planned": len(valid),
        "answered": len(rows),
        "pending": pending,
        "invalid_runs": [s.label for s in planned if not s.truth["valid"]],
        **summarize(rows),
        "failed_tries": len(failed),
        "spent_usd_known": results.spent_usd(valid),
        "tries_of_unknown_cost": sum(_billed(r) is None for r in [*failed, *answers]),
        "rows": rows,
    }


def compare(scores: Mapping[str, Row]) -> Row:
    """The same investigations only: those that every method has answered. Methods without
    any answer are left out (and listed), or nothing would be comparable."""
    skipped = [name for name, s in scores.items() if not s["rows"]]
    scores = {name: s for name, s in scores.items() if s["rows"]}
    keys = [{(r["fault_id"], r["repeat"]) for r in s["rows"]} for s in scores.values()]
    common = set.intersection(*keys) if keys else set()
    methods: dict[str, Row] = {}
    for name, score in scores.items():
        rows = [r for r in score["rows"] if (r["fault_id"], r["repeat"]) in common]
        methods[name] = {
            "held_out": accuracy([r for r in rows if not r["tuned_on"]]),
            "all": accuracy(rows),
            "silent": accuracy([r for r in rows if r["silent"]]),
            "decoys": accuracy([r for r in rows if r["decoys"]]),
            "cost_usd": amounts(r["cost_usd"] for r in rows),
            "priced_as_usd": amounts(r["priced_as_usd"] for r in rows),
            "duration_s": amounts(r["duration_s"] for r in rows),
        }
    answered = {name: len(s["rows"]) for name, s in scores.items()}
    return {
        "investigations": len(common),
        "answered": answered,
        "no_answers_yet": skipped,
        "methods": methods,
    }


# --- text ---------------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _line(name: str, acc: Row) -> str:
    text = f"{name:<24} n={acc['n']:<4} top-1 {_pct(acc['top1'])}  top-3 {_pct(acc['top3'])}"
    if "judged_top1" in acc:
        judged = f"{_pct(acc['judged_top1'])} / {_pct(acc['judged_top3'])}"
        text += f"  [with LLM judge: {judged}]"
    return text


def _amount(name: str, a: Row, unit: str) -> str:
    if a["mean"] is None:
        return f"{name}: unknown"
    unknown = f", {a['unknown']} unknown" if a["unknown"] else ""
    return f"{name}: mean {a['mean']:.4g}{unit}, p50 {a['p50']:.4g}{unit} (n={a['n']}{unknown})"


def text(score: Row) -> str:
    """A short summary for the terminal."""
    groups, spread_ = score["groups"], score["repeats"]
    lines = []
    if not score["complete"]:
        answered = f"{score['answered']} of {score['planned']}"
        lines.append(f"PARTIAL: {answered} investigations answered; not a result")
    names = {"false": "held out", "true": "prompt tuned on these"}
    tuned = groups["tuned_on"]
    lines += [_line(name, tuned[k]) for k, name in names.items() if k in tuned]
    lines.append(_line("all (incl. tuned)", score["overall"]))
    if len(score["answered_by"]) > 1:
        lines.append("MIXED MODELS:")
        lines += [_line(f"  {k}", v) for k, v in groups["answered_by"].items()]
    lines += [_line(f"repeat {k}", v) for k, v in spread_["repeats"].items()]
    if spread_["top1_stdev"] is not None:
        lines.append(f"stdev across repeats: top-1 {_pct(spread_['top1_stdev'])}")
    lines.append(f"statuses: {score['statuses']}; models: {score['answered_by']}")
    c = score["citations"]
    lines.append(
        f"citations: {c['fully_valid_reports']}/{c['reports']} reports fully valid, "
        f"{c['not_in_trace']}/{c['cited']} ids not in the trace, "
        f"{c['unverified_reports']} reports unverified, "
        f"{c['first_submission_accepted']}/{c['submitted']} accepted at first submission"
    )
    lines.append(_amount("billed", score["cost_usd"], " USD"))
    if score["cost_usd"]["total"] == 0 and score["model_calls"]:
        lines.append("  free routes: not a cost; use --price-as")
    if score["tries_of_unknown_cost"]:
        lines.append(f"  {score['tries_of_unknown_cost']} tries of unknown cost")
    if score["priced_as_usd"]["mean"] is not None:
        lines.append(
            _amount(f"cost at {score.get('price_as')} prices", score["priced_as_usd"], " USD")
        )
    lines.append(_amount("time", score["duration_s"], " s"))
    if score["judge"]:
        j = score["judge"]
        lines.append(
            f"LLM judge {score.get('judge_model')}: {j['same']}/{j['asked']} half-right "
            "hypotheses accepted, "
            f"{j['unanswered']} unanswered (count as wrong)"
        )
    if score["invalid_runs"]:
        lines.append(f"left out (injection invalid): {', '.join(score['invalid_runs'])}")
    return "\n".join(lines)


def comparison_text(comparison: Row) -> str:
    lines = [
        f"same {comparison['investigations']} investigations (top-1 / top-3); "
        f"answered: {comparison['answered']}"
    ]
    if comparison["no_answers_yet"]:
        lines.append(f"  not compared, no answers yet: {comparison['no_answers_yet']}")
    for name, m in comparison["methods"].items():
        parts = [
            f"{label} {_pct(m[key]['top1'])} / {_pct(m[key]['top3'])}"
            for key, label in (("held_out", "held out"), ("all", "all"), ("silent", "silent"))
        ]
        cost = m["priced_as_usd"]["mean"]
        cost = m["cost_usd"]["mean"] if cost is None else cost
        parts.append("$ ?" if cost is None else f"${cost:.4f}")
        lines.append(f"  {name:<12} " + "   ".join(parts))
    return "\n".join(lines)
