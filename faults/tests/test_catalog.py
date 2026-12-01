import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from rca_faults import cli
from rca_faults.catalog import (
    CATALOG_FILE,
    COMMITS_DIR,
    REPO_ROOT,
    CatalogError,
    Category,
    Outcome,
    check_against_repo,
    load_catalog,
    parse_catalog,
)

BASE: dict[str, Any] = {
    "id": "rag-example",
    "app": "rag-qa",
    "scenario": "warranty",
    "category": "misconfiguration",
    "title": "t",
    "root_cause": "r",
    "mechanism": {"commit": True},
    "outcome": "wrong_output",
    "silent": True,
    "culprit": {"file": "apps/rag-qa/src/rca_rag_qa/config.py", "commit": "fault"},
    "accepted": {"categories": ["misconfiguration", "empty_retrieval"]},
}


def _fault(**changes: Any) -> dict[str, Any]:
    fault = copy.deepcopy(BASE)
    fault.update(changes)
    return fault


def _catalog(*faults: dict[str, Any]) -> dict[str, Any]:
    return {"version": 1, "faults": list(faults)}


# --- the bundled catalog ---------------------------------------------------------------


def test_bundled_catalog_is_valid() -> None:
    catalog = load_catalog()
    by_id = catalog.by_id()
    assert {"rag-min-score-raised", "tool-fx-api-rate-limited", "notes-wrong-chat-model"} <= set(
        by_id
    )
    assert {f.app for f in catalog.faults} == {"rag-qa", "tool-agent", "notes-pipeline"}
    assert any(f.silent for f in catalog.faults) and any(f.decoys for f in catalog.faults)
    rag = by_id["rag-min-score-raised"]
    assert rag.category is Category.MISCONFIGURATION and rag.outcome is Outcome.WRONG_OUTPUT
    assert rag.culprits[0] == rag.culprit and len(rag.culprits) == 3
    fx = by_id["tool-fx-api-rate-limited"]
    assert [m.id for m in fx.mechanism.mock_faults] == ["fx-rates-429", "decoy-slow-first-turn"]
    assert fx.mechanism.mock_faults[0].status == 429
    # the full benchmark: 30-40 faults, every category, decoys and silent failures
    assert 30 <= len(catalog.faults) <= 40
    assert {f.category for f in catalog.faults} == set(Category)
    assert sum(f.silent for f in catalog.faults) >= 8
    assert sum(bool(f.decoys) for f in catalog.faults) >= 6
    for app in ("rag-qa", "tool-agent", "notes-pipeline"):
        assert sum(f.app == app for f in catalog.faults) >= 10
        assert catalog.run_env[app]["DEPLOYMENT_ID"].startswith(app)


def test_minimal_fault_parses() -> None:
    fault = parse_catalog(_catalog(_fault())).faults[0]
    assert fault.decoys == () and fault.accepted.culprits == ()
    assert fault.mechanism.env == {} and fault.mechanism.mock_faults == ()


# --- schema errors ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": "Bad_Id"}, "id"),
        ({"app": "web-shop"}, "app"),
        ({"category": "cosmic_rays"}, "category"),
        ({"outcome": "flaky"}, "outcome"),
        ({"title": ""}, "title"),
        ({"surprise": 1}, "Extra inputs"),
        ({"mechanism": {}}, "mechanism needs commit, env or mock_faults"),
        ({"mechanism": {"env": {"lower": "x"}}}, "env keys must look like env vars"),
        ({"mechanism": {"mock_faults": [{"id": "x", "endpoint": "chat"}]}}, "does nothing"),
        (
            {
                "mechanism": {
                    "mock_faults": [{"id": "x", "status": 429}, {"id": "x", "status": 500}]
                }
            },
            "duplicate fault id",
        ),
        ({"mechanism": {"mock_faults": "nope"}}, "faults must be a list"),
        ({"culprit": {}}, "at least one of span, file, config_key, commit"),
        ({"culprit": {"symbol": "f", "span": "s"}}, "symbol needs a file"),
        ({"culprit": {"file": "/etc/passwd"}}, "repo-relative"),
        ({"culprit": {"file": "apps/../secret"}}, "repo-relative"),
        ({"culprit": {"file": "apps\\rag-qa\\x.py"}}, "repo-relative"),
        ({"culprit": {"file": "apps//x.py"}}, "repo-relative"),
        ({"culprit": {"config_key": "min score"}}, "config_key"),
        ({"culprit": {"commit": "abc123"}}, "commit"),
        ({"accepted": {"categories": []}}, "at least 1"),
        ({"accepted": {"categories": ["empty_retrieval"]}}, "must start with the fault's category"),
        (
            {"accepted": {"categories": ["misconfiguration", "misconfiguration"]}},
            "duplicates",
        ),
        ({"outcome": "failed"}, "silent fault must have outcome wrong_output"),
        (
            {"mechanism": {"env": {"RAG_TOP_K": "0"}}},
            "culprit commit 'fault' needs mechanism.commit",
        ),
        (
            {
                "accepted": {
                    "categories": ["misconfiguration"],
                    "culprits": [
                        {"file": "apps/rag-qa/src/rca_rag_qa/config.py", "commit": "fault"}
                    ],
                }
            },
            "repeats a culprit",
        ),
        (
            {
                "culprit": {"span": "rag.retrieve"},
                "mechanism": {"env": {"RAG_MIN_SCORE": "0.9"}},
                "decoys": [{"span": "rag.retrieve", "kind": "slow", "note": "n"}],
            },
            "also accepted culprits",
        ),
        ({"decoys": [{"span": "s", "kind": "spooky", "note": "n"}]}, "kind"),
    ],
)
def test_invalid_faults_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(CatalogError, match=message):
        parse_catalog(_catalog(_fault(**changes)))


def test_catalog_level_errors() -> None:
    with pytest.raises(CatalogError, match="duplicate fault id"):
        parse_catalog(_catalog(_fault(), _fault()))
    with pytest.raises(CatalogError, match="version"):
        parse_catalog({"version": 2, "faults": []})
    with pytest.raises(CatalogError, match="faults"):
        parse_catalog({"version": 1})
    with pytest.raises(CatalogError, match="run_env keys must look like env vars"):
        parse_catalog({**_catalog(_fault()), "run_env": {"rag-qa": {"lower": "x"}}})
    with pytest.raises(CatalogError, match="run_env"):
        parse_catalog({**_catalog(_fault()), "run_env": {"no-such-app": {"X": "1"}}})


def test_env_for_layers_fault_env_over_run_env() -> None:
    catalog = parse_catalog(
        {
            **_catalog(
                _fault(mechanism={"env": {"A": "fault", "B": "b"}}, culprit={"config_key": "A"})
            ),
            "run_env": {"rag-qa": {"A": "run", "C": "c"}, "tool-agent": {"D": "d"}},
        }
    )
    assert catalog.env_for(catalog.faults[0]) == {"A": "fault", "B": "b", "C": "c"}


# --- repo cross-checks -----------------------------------------------------------------


def test_repo_checks_flag_unknown_scenarios_and_missing_files() -> None:
    catalog = parse_catalog(
        _catalog(
            _fault(id="setup-target", scenario="ingest"),  # setup scenarios are not targets
            _fault(
                id="no-such-scenario",
                scenario="nope",
                mechanism={"env": {"X": "1"}},
                culprit={"config_key": "X"},
            ),
            _fault(
                id="missing-file",
                mechanism={"env": {"X": "1"}},
                culprit={"file": "apps/rag-qa/src/rca_rag_qa/nope.py"},
            ),
        )
    )
    problems = check_against_repo(catalog)
    assert len(problems) == 4 + len(list((REPO_ROOT / COMMITS_DIR).glob("*.patch")))
    assert problems[0].startswith("setup-target: scenario 'ingest' is not a healthy rag-qa")
    assert problems[1] == "setup-target: commit fault has no faults/commits/setup-target.patch"
    assert problems[2].startswith("no-such-scenario: scenario 'nope'")
    assert (
        problems[3]
        == "missing-file: culprit file apps/rag-qa/src/rca_rag_qa/nope.py does not exist"
    )
    # the bundled patches have no fault in this catalog
    assert all(p.startswith("faults/commits/") for p in problems[4:])
    assert (
        "faults/commits/rag-min-score-raised.patch: no commit fault with id 'rag-min-score-raised'"
        in problems[4:]
    )


def test_unreadable_scenarios_file(tmp_path: Path) -> None:
    catalog = parse_catalog(_catalog(_fault()))
    with pytest.raises(CatalogError, match="cannot read scenarios of rag-qa"):
        check_against_repo(catalog, tmp_path)


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="cannot read catalog"):
        load_catalog(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("faults: [unclosed", encoding="utf-8")
    with pytest.raises(CatalogError, match="cannot read catalog"):
        load_catalog(bad)
    bad.write_text(yaml.safe_dump(_catalog(_fault(scenario="nope"))), encoding="utf-8")
    with pytest.raises(CatalogError, match="does not match the repo"):
        load_catalog(bad)


# --- CLI -------------------------------------------------------------------------------


def test_cli_validate(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["validate"])
    out = capsys.readouterr().out
    assert out.startswith("OK: ") and "rag-qa" in out and " silent, " in out


def test_cli_validate_invalid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(_catalog(_fault(outcome="failed"))), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["--catalog", str(bad), "validate"])
    assert exc.value.code == 1
    assert "silent fault must have outcome wrong_output" in capsys.readouterr().err


def test_cli_list(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["list"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("rag-min-score-raised") and " S-  " in lines[0]
    cli.main(["--catalog", str(CATALOG_FILE), "list", "--json"])
    rows = json.loads(capsys.readouterr().out)
    fx = next(r for r in rows if r["id"] == "tool-fx-api-rate-limited")
    assert fx["decoys"][0]["kind"] == "slow"
