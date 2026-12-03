"""Does a hypothesis name the true root cause? Deterministic, no LLM.

A hypothesis is a hit when its category is accepted for the fault AND its culprit names
everything that one accepted culprit sets (see the fault catalog), AND its culprit is not
located at a decoy span. Naming more than that (say, an innocent commit as well) is not a
miss, but is reported as `wrong_commit`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rca_agent.report import Culprit, Hypothesis

Spans = Mapping[str, str]  # span_id -> span name


@dataclass(frozen=True)
class Match:
    category: bool
    culprit: bool
    decoy: bool
    wrong_commit: bool

    @property
    def hit(self) -> bool:
        return self.category and self.culprit and not self.decoy

    @property
    def near_miss(self) -> bool:
        """Half right: the only kind an LLM judge may decide on."""
        return not self.decoy and self.category != self.culprit


def span_name(culprit: Culprit, spans: Spans | None) -> str | None:
    if culprit.span_name is not None or culprit.span_id is None or spans is None:
        return culprit.span_name
    return spans.get(culprit.span_id)


def same_symbol(truth: str, named: str) -> bool:
    """Equal, or one leaves out the qualifier (the file is always compared as well): `run`
    is enough for `A.run`, and `pkg.mod.run` is `run`, but `A` is not `A.run` and, for a
    module-level `run`, neither is `A.run` (a method of some class)."""
    a, b = (s.strip().removesuffix("()") for s in (truth, named))
    if a == b or a.endswith(f".{b}"):
        return True
    module = b.removesuffix(f".{a}")
    return module != b and module == module.lower()


def names_culprit(truth: Mapping[str, Any], named: Culprit, spans: Spans | None) -> bool:
    """`named` sets everything that the accepted culprit `truth` sets."""
    if not any(truth.get(k) for k in ("span", "file", "symbol", "config_key", "commit")):
        return False
    span, commit = truth.get("span"), truth.get("commit")
    if span and span_name(named, spans) != span:
        return False
    if truth.get("file") and named.file != truth["file"]:
        return False
    if truth.get("symbol") and not (named.symbol and same_symbol(truth["symbol"], named.symbol)):
        return False
    if truth.get("config_key") and named.config_key != truth["config_key"]:
        return False
    # the agent may shorten a SHA (>= 7 digits, checked by the report schema)
    return not commit or bool(named.commit and commit.startswith(named.commit))


def _wrong_commit(truth: Mapping[str, Any], named: Culprit) -> bool:
    if named.commit is None:
        return False
    at_fault = truth["repo"]["fault_commit"]
    return not (at_fault and at_fault.startswith(named.commit))


def match(truth: Mapping[str, Any], hypothesis: Hypothesis, spans: Spans | None) -> Match:
    """`truth` is a run of ground_truth.json (its culprits have commits resolved)."""
    named = hypothesis.culprit
    culprits: Sequence[Mapping[str, Any]] = truth["culprits"]
    decoys = {d["span"] for d in truth["decoys"]}
    return Match(
        category=hypothesis.category.value in truth["accepted_categories"],
        culprit=any(names_culprit(c, named, spans) for c in culprits),
        decoy=span_name(named, spans) in decoys,
        wrong_commit=_wrong_commit(truth, named),
    )
