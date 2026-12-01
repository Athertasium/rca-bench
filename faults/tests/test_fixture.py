import copy
import hashlib
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from rca_faults import cli, fixture
from rca_faults.catalog import Catalog, check_against_repo, load_catalog, parse_catalog
from rca_faults.fixture import FixtureError, build, checkout, load_manifest
from rca_faults.fixture_spec import FixtureSpec, load_spec

# --- a tiny source repo -------------------------------------------------------------------

SPEC: dict[str, Any] = {
    "version": 1,
    "include": ["apps/x"],
    "exclude": ["apps/*/mock/**"],
    "forbidden": [r"\bfaults?\b"],
    "committer": {"name": "CI", "email": "ci@example.test"},
    "root_files": {".gitignore": "node_modules\n__pycache__/\n"},
    "history": [
        {
            "message": "skeleton",
            "author": "Ann <ann@example.test>",
            "date": "2026-01-01T10:00:00+00:00",
            "paths": [".gitignore"],
        },
        {
            "message": "add x",
            "author": "Bob <bob@example.test>",
            "date": "2026-01-02T10:00:00+01:00",
            "paths": ["apps/x"],
        },
    ],
}

FAULT: dict[str, Any] = {
    "id": "x-limit-raised",
    "app": "rag-qa",
    "scenario": "warranty",
    "category": "misconfiguration",
    "title": "t",
    "root_cause": "r",
    "mechanism": {"commit": True},
    "outcome": "failed",
    "culprit": {"file": "apps/x/conf.py", "commit": "fault"},
    "accepted": {"categories": ["misconfiguration"]},
}
OTHER = {**FAULT, "id": "x-main-broken", "culprit": {"file": "apps/x/main.py", "commit": "fault"}}


def _patch(
    old: str = "LIMIT = 1",
    new: str = "LIMIT = 9",
    date: str = "Tue, 24 Nov 2026 15:22:00 -0500",
    file: str = "apps/x/conf.py",
) -> str:
    return (
        "From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001\n"
        "From: Dana Whitfield <dana@example.test>\n"
        f"Date: {date}\n"
        "Subject: [PATCH] tune limit\n\n"
        "Tighter limit.\n---\n"
        f"diff --git a/{file} b/{file}\n"
        f"--- a/{file}\n+++ b/{file}\n"
        f"@@ -1 +1 @@\n-{old}\n+{new}\n"
    )


MAIN_PATCH = _patch("print('x')", "print(1)", file="apps/x/main.py")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")  # LF on Windows too


def _git(cwd: Path, *args: str) -> str:
    return fixture.git(cwd, *args)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "src"
    _write(root / "apps/x/conf.py", "LIMIT = 1\n")
    _write(root / "apps/x/main.py", "print('x')\n")
    _write(root / "apps/x/mock/replies.yaml", "a fault: here\n")  # excluded, so not a leak
    _write(root / "apps/x/node_modules/pkg/index.js", "//\n")
    _write(root / "apps/y/other.py", "y = 1\n")
    _write(root / ".gitignore", "node_modules/\n")
    _write(root / "faults/commits/x-limit-raised.patch", _patch())
    _write(root / "faults/commits/x-main-broken.patch", MAIN_PATCH)
    _git(tmp_path, "init", "-q", "-b", "main", str(root))
    _git(root, "add", "-A")
    ident = {"GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@b.c"}
    ident |= {"GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@b.c"}
    fixture.git(root, "commit", "-q", "-m", "init", env=fixture._isolated_env(ident))
    return root


def _spec(**changes: Any) -> FixtureSpec:
    return FixtureSpec.model_validate(copy.deepcopy(SPEC) | changes)


def _catalog(*faults: dict[str, Any]) -> Catalog:
    return parse_catalog({"version": 1, "faults": list(faults) or [FAULT]})


def _build(source: Path, tmp_path: Path, **kw: Any) -> fixture.Manifest:
    catalog = kw.pop("catalog", _catalog())
    return build(catalog, kw.pop("spec", _spec()), root=source, work=tmp_path / "w")


def _checkout(source: Path, tmp_path: Path, fault_id: str | None = None) -> Path:
    return checkout(fault_id, _spec(), root=source, work=tmp_path / "w")


# --- build --------------------------------------------------------------------------------


def test_build_creates_history_and_fault_branch(source: Path, tmp_path: Path) -> None:
    m = _build(source, tmp_path)
    repo = tmp_path / "w" / "fixture"
    log = _git(repo, "log", "--format=%an|%s", "main").splitlines()
    assert log == ["Bob|add x", "Ann|skeleton"]
    files = set(_git(repo, "ls-files").split())
    assert files == {".gitignore", "apps/x/conf.py", "apps/x/main.py"}  # no mock/, y/, faults/
    entry = m.faults["x-limit-raised"]
    assert entry.branch == "fault/x-limit-raised" and entry.head == entry.fault_commit
    assert _git(repo, "show", f"{entry.fault_commit}:apps/x/conf.py") == "LIMIT = 9\n"
    assert _git(repo, "log", "-1", "--format=%an|%cn|%aI|%cI|%s", entry.fault_commit).strip() == (
        "Dana Whitfield|CI|2026-11-24T15:22:00-05:00|2026-11-24T15:22:00-05:00|tune limit"
    )
    assert m.source_head == _git(source, "rev-parse", "HEAD").strip() and not m.source_dirty
    assert load_manifest(tmp_path / "w") == m


def test_build_is_deterministic_and_replaces_old_fixture(source: Path, tmp_path: Path) -> None:
    first = _build(source, tmp_path)
    _checkout(source, tmp_path, "x-limit-raised")
    second = _build(source, tmp_path)
    assert first == second
    assert sorted(p.name for p in (tmp_path / "w").iterdir()) == ["fixture", "fixture.json"]
    assert (source / "apps/x/node_modules/pkg/index.js").is_file()  # links never followed


def test_noise_commits_after_the_fault(source: Path, tmp_path: Path) -> None:
    noise = _patch("print('x')", "print('x!')", "Wed, 25 Nov 2026 09:00:00 +0000", "apps/x/main.py")
    _write(source / "faults/commits/x-limit-raised.patch", _patch() + "-- \n2.50.0\n\n" + noise)
    entry = _build(source, tmp_path).faults["x-limit-raised"]
    repo = tmp_path / "w" / "fixture"
    assert entry.head != entry.fault_commit
    assert _git(repo, "rev-parse", f"{entry.head}~1").strip() == entry.fault_commit


def test_snapshot_reports_uncommitted_changes(source: Path, tmp_path: Path) -> None:
    _write(source / "apps/x/main.py", "print('changed')\n")
    _write(source / "apps/x/new.py", "n = 1\n")
    m = _build(source, tmp_path, catalog=_catalog())
    assert m.source_dirty
    assert "apps/x/new.py" in _git(tmp_path / "w" / "fixture", "ls-files").split()


def test_snapshot_normalizes_crlf_text_but_not_binary(source: Path, tmp_path: Path) -> None:
    (source / "apps/x/main.py").write_bytes(b"print('x')\r\n")  # an editor left CRLF
    (source / "apps/x/blob.bin").write_bytes(b"\x00\r\n")
    first = _build(source, tmp_path)
    repo = tmp_path / "w" / "fixture"
    assert _git(repo, "show", "main:apps/x/main.py") == "print('x')\n"
    assert (repo / "apps/x/blob.bin").read_bytes() == b"\x00\r\n"
    (source / "apps/x/main.py").write_bytes(b"print('x')\n")
    assert _build(source, tmp_path).main == first.main  # line endings do not change SHAs


def test_forbidden_text_fails_the_build(source: Path, tmp_path: Path) -> None:
    _write(source / "apps/x/notes.md", "ok\nthis line names a Fault\n")
    with pytest.raises(FixtureError, match=r"apps/x/notes\.md:2: this line names a Fault"):
        _build(source, tmp_path)


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        (None, "missing patch"),
        (_patch("LIMIT = 5", "LIMIT = 9"), "does not apply"),
        (_patch(date="Thu, 01 Jan 2026 00:00:00 +0000"), "dated after fixture main"),
        (MAIN_PATCH, "does not touch culprit apps/x/conf.py"),
    ],
)
def test_bad_patches(source: Path, tmp_path: Path, patch: str | None, message: str) -> None:
    good = _build(source, tmp_path)  # a previous good fixture ...
    path = source / "faults/commits/x-limit-raised.patch"
    if patch is None:
        path.unlink()
    else:
        _write(path, patch)
    with pytest.raises(FixtureError, match=message):
        _build(source, tmp_path)
    # ... is untouched (a failed build never gets as far as replacing it), no tmp left over
    assert sorted(p.name for p in (tmp_path / "w").iterdir()) == ["fixture", "fixture.json"]
    assert load_manifest(tmp_path / "w") == good
    assert _git(_checkout(source, tmp_path), "rev-parse", "HEAD").strip() == good.main


def test_build_errors_from_the_spec(source: Path, tmp_path: Path) -> None:
    history = copy.deepcopy(SPEC["history"])
    history[1]["paths"] = ["apps/x/conf.py"]  # main.py has no owner
    with pytest.raises(FixtureError, match=r"no history commit owns apps/x/main\.py"):
        _build(source, tmp_path, spec=_spec(history=history))
    history = copy.deepcopy(SPEC["history"])
    history.append({**history[1], "date": "2026-02-01T00:00:00Z", "paths": ["apps/x/conf.py"]})
    with pytest.raises(FixtureError, match="has no files"):
        _build(source, tmp_path, spec=_spec(history=history))
    with pytest.raises(FixtureError, match="nothing to snapshot"):
        _build(source, tmp_path, spec=_spec(include=["apps/none"]))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"include": ["../x"]}, "normalized relative POSIX path"),
        ({"root_files": {"a/b": "x"}}, "top-level names"),
        ({"root_files": {"apps": "x"}}, "clash with include"),
        ({"forbidden": ["("]}, "bad forbidden regex"),
        ({"history": [{**SPEC["history"][0], "author": "nobody"}]}, "Name <email>"),
        ({"history": [{**SPEC["history"][0], "date": "2026-01-01T10:00:00"}]}, "UTC offset"),
        ({"history": [SPEC["history"][1], SPEC["history"][0]]}, "strictly increase"),
    ],
)
def test_invalid_specs(changes: dict[str, Any], message: str, tmp_path: Path) -> None:
    path = tmp_path / "spec.yaml"
    _write(path, yaml.safe_dump(copy.deepcopy(SPEC) | changes))
    with pytest.raises(FixtureError, match=message):
        load_spec(path)


def test_bundled_spec_is_valid() -> None:
    spec = load_spec()
    assert spec.include == ("apps/rag-qa", "apps/tool-agent", "apps/notes-pipeline")
    assert spec.forbidden


# --- checkout -----------------------------------------------------------------------------


def test_checkout_is_a_standalone_clone(source: Path, tmp_path: Path) -> None:
    m = _build(source, tmp_path, catalog=_catalog(FAULT, OTHER))
    entry = m.faults["x-limit-raised"]
    tree = _checkout(source, tmp_path, "x-limit-raised")
    name = hashlib.sha256(b"fault/x-limit-raised").hexdigest()[:12]
    assert tree == tmp_path / "w" / "checkouts" / name / "lumen-services"  # no fault id in path
    assert (tree / "apps/x/conf.py").read_text(encoding="utf-8") == "LIMIT = 9\n"
    assert (tree / "apps/x/node_modules/pkg/index.js").is_file()  # linked in
    assert _git(tree, "status", "--porcelain") == ""  # the link is ignored
    # nothing about the origin, the branch name or the other fault is reachable
    assert _git(tree, "for-each-ref", "--format=%(refname)").split() == ["refs/heads/main"]
    assert _git(tree, "remote") == ""
    assert _git(tree, "reflog", "--all") == ""
    assert _git(tree, "rev-parse", "HEAD").strip() == entry.head
    other = m.faults["x-main-broken"].fault_commit
    with pytest.raises(FixtureError):
        _git(tree, "cat-file", "-e", other)
    config = (tree / ".git" / "config").read_text(encoding="utf-8")
    assert "fault" not in config and "origin" not in config
    blame = _git(tree, "blame", "--porcelain", "--", "apps/x/conf.py")
    assert blame.startswith(entry.fault_commit)


def test_checkout_is_recreated_every_time(source: Path, tmp_path: Path) -> None:
    m = _build(source, tmp_path)
    main = _checkout(source, tmp_path)
    assert _git(main, "rev-parse", "HEAD").strip() == m.main
    assert (main / "apps/x/conf.py").read_text(encoding="utf-8") == "LIMIT = 1\n"
    _write(main / "apps/x/conf.py", "LIMIT = 0\n")
    _write(main / "apps/x/__pycache__/conf.pyc", "stale")
    again = _checkout(source, tmp_path)
    assert again == main
    assert (main / "apps/x/conf.py").read_text(encoding="utf-8") == "LIMIT = 1\n"
    assert not (main / "apps/x/__pycache__").exists()
    assert (source / "apps/x/node_modules/pkg/index.js").is_file()


def test_checkout_errors(source: Path, tmp_path: Path) -> None:
    work = tmp_path / "w"
    with pytest.raises(FixtureError, match="rca-faults fixture build"):
        _checkout(source, tmp_path)
    _build(source, tmp_path)
    with pytest.raises(FixtureError, match="has no fault branch"):
        _checkout(source, tmp_path, "nope")
    _write(work / "fixture.json", "{")
    with pytest.raises(FixtureError, match="unreadable fixture manifest"):
        load_manifest(work)


def test_link_failure_is_a_fixture_error(source: Path, tmp_path: Path) -> None:
    _build(source, tmp_path)
    tree = _checkout(source, tmp_path)
    fixture._unlink_links(tree / "apps/x")
    (tree / "apps/x/node_modules").mkdir()  # a real directory where the link goes
    with pytest.raises(FixtureError, match="cannot link"):
        fixture._link_node_modules(tree, _spec(), source)


def test_discard_unlinks_links_anywhere_and_refuses_outside(tmp_path: Path) -> None:
    work, target = tmp_path / "w", tmp_path / "precious"
    _write(target / "keep.txt", "keep")
    tree = work / "tree"
    (tree / "deep/er").mkdir(parents=True)
    link = tree / "deep/er/link"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    fixture._discard(tree, work)
    assert not tree.exists() and (target / "keep.txt").is_file()
    with pytest.raises(FixtureError, match="refusing to delete"):
        fixture._discard(target, work)
    with pytest.raises(FixtureError, match="refusing to delete the work dir"):
        fixture._discard(work, work)
    assert target.is_dir()


def test_git_failure_is_a_fixture_error(tmp_path: Path) -> None:
    with pytest.raises(FixtureError, match="git rev-parse HEAD failed"):
        fixture.git(tmp_path, "rev-parse", "HEAD")


def test_work_dir_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RCA_FIXTURE_DIR", str(tmp_path))
    assert fixture.work_dir() == tmp_path
    monkeypatch.delenv("RCA_FIXTURE_DIR")
    assert fixture.work_dir().parts[-2:] == ("faults", ".work")


# --- catalog cross-checks + CLI -------------------------------------------------------------


def test_catalog_requires_matching_patches(source: Path) -> None:
    _write(source / "apps/rag-qa/scenarios.json", '{"scenarios": [{"id": "warranty"}]}')
    for app in ("tool-agent", "notes-pipeline"):
        _write(source / "apps" / app / "scenarios.json", '{"scenarios": []}')
    assert check_against_repo(_catalog(FAULT, OTHER), source) == []
    _write(source / "faults/commits/orphan.patch", "x")
    (source / "faults/commits/x-limit-raised.patch").unlink()
    assert check_against_repo(_catalog(FAULT, OTHER), source) == [
        "x-limit-raised: commit fault has no faults/commits/x-limit-raised.patch",
        "faults/commits/orphan.patch: no commit fault with id 'orphan'",
    ]


def test_real_fixture_via_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real apps + catalog: deterministic SHAs, fault branches, standalone checkouts."""
    monkeypatch.setenv("RCA_FIXTURE_DIR", str(tmp_path / "w"))
    cli.main(["fixture", "build"])
    first = capsys.readouterr().out
    cli.main(["fixture", "build"])
    assert capsys.readouterr().out == first
    commit_faults = [f.id for f in load_catalog().faults if f.mechanism.commit]
    assert first.startswith("main  ")
    assert all(f"fault/{i}  fault commit " in first for i in commit_faults)
    files = _git(tmp_path / "w" / "fixture", "ls-files").split()
    assert not [f for f in files if "/mock/" in f or "/tests/" in f or "/test/" in f]
    assert all(f.startswith("apps/") or "/" not in f for f in files)
    cli.main(["fixture", "checkout", "rag-min-score-raised"])
    tree = Path(capsys.readouterr().out.strip())
    config = (tree / "apps/rag-qa/src/rca_rag_qa/config.py").read_text(encoding="utf-8")
    assert "min_score: float = 0.9" in config
    with pytest.raises(SystemExit) as exc:
        cli.main(["fixture", "checkout", "tool-fx-api-rate-limited"])
    assert exc.value.code == 1 and "has no fault branch" in capsys.readouterr().err
