from __future__ import annotations

from typing import Any

import pytest

from rca_agent.report import Hypothesis
from rca_bench import matching
from rca_faults.catalog import load_catalog

SHA = "7d96d22262aa76344a8a8a3877f9730f78d836eb"
OTHER = "f" * 40
SPAN = "a" * 16
SPANS = {SPAN: "rag.retrieve", "b" * 16: "chat mock-model"}
FILE = "apps/rag-qa/src/rca_rag_qa/pipeline.py"


def truth(**extra: Any) -> dict[str, Any]:
    run = {
        "accepted_categories": ["empty_retrieval", "bad_deploy"],
        "culprits": [
            {"span": "rag.retrieve", "file": FILE, "symbol": "RagPipeline.retrieve", "commit": SHA},
            {"file": FILE, "commit": SHA},
            {"file": FILE, "symbol": "RagPipeline.retrieve"},
        ],
        "decoys": [{"span": "chat mock-model", "kind": "slow", "note": "n"}],
        "repo": {"fault_commit": SHA},
    }
    return run | extra


def hyp(category: str = "empty_retrieval", **culprit: Any) -> Hypothesis:
    return Hypothesis.model_validate(
        {"category": category, "culprit": culprit, "statement": "s", "span_ids": [SPAN],
         "confidence": 0.5}
    )  # fmt: skip


@pytest.mark.parametrize(
    "culprit",
    [
        {"file": FILE, "commit": SHA},
        {"file": FILE, "commit": SHA[:7]},
        {"file": FILE, "symbol": "retrieve"},
        {"file": FILE, "symbol": "rca_rag_qa.pipeline.RagPipeline.retrieve()"},
        {"file": FILE, "commit": SHA, "config_key": "X", "span_name": "rag.retrieve"},
    ],
)
def test_hits(culprit: dict[str, Any]) -> None:
    found = matching.match(truth(), hyp(**culprit), SPANS)
    assert found.hit and not found.near_miss and not found.wrong_commit


@pytest.mark.parametrize(
    "culprit",
    [
        {"span_name": "rag.retrieve"},  # the failing span alone, when code is at fault
        {"file": FILE},
        {"commit": SHA},
        {"file": FILE, "commit": OTHER},
        {"file": FILE, "symbol": "RagPipeline"},
        {"file": FILE, "symbol": "Other.retrieve"},
        {"file": FILE, "symbol": "a / retrieve / b"},  # no credit for lists
        {"file": "apps/x.py", "commit": SHA},
    ],
)
def test_incomplete_or_wrong_culprits_miss(culprit: dict[str, Any]) -> None:
    found = matching.match(truth(), hyp(**culprit), SPANS)
    assert not found.culprit and not found.hit and found.near_miss


def test_module_level_symbols() -> None:
    assert matching.same_symbol("search", "rca_tool_agent.kb.search")
    assert not matching.same_symbol("search", "Other.search")
    assert not matching.same_symbol("search", "research")


def test_category_must_be_accepted() -> None:
    found = matching.match(truth(), hyp("timeout", file=FILE, commit=SHA), SPANS)
    assert found.culprit and not found.hit and found.near_miss
    both_wrong = matching.match(truth(), hyp("timeout", commit=OTHER), SPANS)
    assert not both_wrong.near_miss


@pytest.mark.parametrize("where", [{"span_name": "chat mock-model"}, {"span_id": "b" * 16}])
def test_naming_a_decoy_is_a_miss_and_not_judged(where: dict[str, str]) -> None:
    found = matching.match(truth(), hyp(file=FILE, commit=SHA, **where), SPANS)
    assert found.culprit and found.decoy and not found.hit and not found.near_miss


def test_span_id_alone_names_the_span() -> None:
    run = truth(culprits=[{"span": "rag.retrieve"}], decoys=[], repo={"fault_commit": None})
    assert matching.match(run, hyp(span_id=SPAN), SPANS).hit
    assert not matching.match(run, hyp(span_id=SPAN), None).hit  # trace not available
    blamed = matching.match(run, hyp(span_id=SPAN, commit=OTHER), SPANS)
    assert blamed.hit and blamed.wrong_commit  # a hit, but visibly overclaiming


def test_config_key_and_empty_truth() -> None:
    run = truth(culprits=[{"config_key": "RAG_MIN_SCORE"}])
    assert matching.match(run, hyp(config_key="RAG_MIN_SCORE"), SPANS).hit
    assert not matching.match(run, hyp(config_key="RAG_TOP_K"), SPANS).culprit
    assert not matching.match(truth(culprits=[{}]), hyp(file=FILE), SPANS).culprit


@pytest.mark.parametrize("fault", load_catalog().faults, ids=lambda f: f.id)
def test_every_accepted_answer_of_the_catalog_is_a_hit(fault: Any) -> None:
    """Also pins the vocabulary: each ground truth can be expressed as a report."""
    dumped = [c.model_dump(mode="json", exclude_none=True) for c in fault.culprits]
    culprits = [c | ({"commit": SHA} if "commit" in c else {}) for c in dumped]
    run = {
        "accepted_categories": [c.value for c in fault.accepted.categories],
        "culprits": culprits,
        "decoys": [d.model_dump() for d in fault.decoys],
        "repo": {"fault_commit": SHA if fault.mechanism.commit else None},
    }
    for category in run["accepted_categories"]:
        for culprit in culprits:
            named = {("span_name" if k == "span" else k): v for k, v in culprit.items()}
            assert matching.match(run, hyp(category, **named), None).hit
