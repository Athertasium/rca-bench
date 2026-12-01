import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from rca_agent.tools import ToolError
from rca_agent.tools.repo import (
    FallbackRepo,
    FetchSourceArgs,
    GitBlameArgs,
    LocalGitRepo,
    RecentCommitsArgs,
    RepoTools,
    RepoUnavailable,
    ShowCommitArgs,
)

CONFIG_V1 = "".join(f"line {n}\n" for n in range(1, 31)).replace("line 10\n", "MIN_SCORE = 0.2\n")


def _git(repo: Path, *args: str, date: str = "2026-11-01T10:00:00+00:00", who: str = "Ann") -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": who, "GIT_AUTHOR_EMAIL": f"{who.lower()}@example.test",
            "GIT_COMMITTER_NAME": who, "GIT_COMMITTER_EMAIL": f"{who.lower()}@example.test",
            "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}  # fmt: skip
    out = subprocess.run(  # noqa: S603 - test helper, fixed argv
        ["git", *args],  # noqa: S607 - git from PATH
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _write(root / "apps/rag/config.py", CONFIG_V1)
    _write(root / "README.md", "# demo\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial import")
    _write(root / "apps/rag/config.py", CONFIG_V1.replace("0.2", "0.9"))
    _git(root, "commit", "-q", "-am", "tune: tighten threshold\n\nbody text",
         date="2026-11-24T15:22:00-05:00", who="Dana")  # fmt: skip
    _write(root / "apps/rag/config.py", CONFIG_V1.replace("0.2", "0.5"))  # uncommitted edit
    return root


def _tools(repo: Path) -> RepoTools:
    return RepoTools(LocalGitRepo(repo))


def test_fetch_source_reads_head_not_the_working_tree(repo: Path) -> None:
    out = _tools(repo).fetch_source(FetchSourceArgs(path="apps/rag/config.py", line=10, context=2))
    assert (out["start_line"], out["end_line"], out["total_lines"]) == (8, 12, 30)
    assert out["lines"][2] == "   10  MIN_SCORE = 0.9"  # committed value, not the edit


def test_fetch_source_windows(repo: Path) -> None:
    tools = _tools(repo)
    out = tools.fetch_source(FetchSourceArgs(path="apps/rag/config.py", start_line=28, end_line=99))
    assert (out["start_line"], out["end_line"]) == (28, 30)
    out = tools.fetch_source(FetchSourceArgs(path="apps/rag/config.py", line=1, context=3))
    assert (out["start_line"], out["end_line"]) == (1, 4)
    whole = tools.fetch_source(FetchSourceArgs(path="README.md"))
    assert whole["lines"] == ["    1  # demo"]
    with pytest.raises(ToolError, match="has only 30 lines"):
        tools.fetch_source(FetchSourceArgs(path="apps/rag/config.py", start_line=40))
    with pytest.raises(ToolError, match=r"no file 'nope\.py' at HEAD"):
        tools.fetch_source(FetchSourceArgs(path="nope.py"))


def test_git_blame_names_the_commit_that_changed_the_line(repo: Path) -> None:
    out = _tools(repo).git_blame(GitBlameArgs(path="apps/rag/config.py", start_line=9, end_line=10))
    first, changed = out["lines"]
    assert out["commits"][first["commit"]]["summary"] == "initial import"
    assert first["text"] == "line 9" and "note" not in out
    info = out["commits"][changed["commit"]]
    assert info["author"] == "Dana" and info["summary"] == "tune: tighten threshold"
    assert info["date"] == "2026-11-24T20:22:00+00:00" and changed["line"] == 10
    assert changed["commit"] == _git(repo, "rev-parse", "HEAD").strip()
    with pytest.raises(ToolError, match="end_line must be >= start_line"):
        _tools(repo).git_blame(GitBlameArgs(path="apps/rag/config.py", start_line=5, end_line=4))


def test_recent_commits_and_show_commit(repo: Path) -> None:
    tools = _tools(repo)
    out = tools.recent_commits(RecentCommitsArgs())
    assert [c["subject"] for c in out["commits"]] == ["tune: tighten threshold", "initial import"]
    assert out["commits"][0]["files"] == ["apps/rag/config.py"]
    assert out["repo"] == {"backend": "local git", "ref": "HEAD", "head": out["commits"][0]["sha"]}
    assert out["commits"][0]["files_total"] == 1
    only_readme = tools.recent_commits(RecentCommitsArgs(path="README.md", limit=5))
    assert [c["subject"] for c in only_readme["commits"]] == ["initial import"]
    shown = tools.show_commit(ShowCommitArgs(commit=out["commits"][0]["sha"][:8].upper()))
    assert shown["message"] == "tune: tighten threshold\n\nbody text" and shown["author"] == "Dana"
    assert shown["files"] == [{"status": "M", "path": "apps/rag/config.py"}]
    assert "-MIN_SCORE = 0.2" in shown["diff"] and "+MIN_SCORE = 0.9" in shown["diff"]
    with pytest.raises(ToolError):
        tools.show_commit(ShowCommitArgs(commit="deadbeef"))


@pytest.mark.parametrize(
    "path", ["../secret", "/etc/passwd", "C:/x", "a\\b", "-n", "--output=x", ".", "a/../b", ""]
)
def test_paths_cannot_escape_or_inject_options(path: str) -> None:
    with pytest.raises(ValueError, match=r"repo-relative|String should"):
        FetchSourceArgs(path=path)


@pytest.mark.parametrize("commit", ["--output=/tmp/x", "HEAD", "main", "abc", "g" * 8, "a" * 41])
def test_commit_ids_must_be_hex(commit: str) -> None:
    with pytest.raises(ValueError, match="pattern"):
        ShowCommitArgs(commit=commit)


def test_a_missing_git_repo_is_a_tool_error(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="not a git repository"):
        LocalGitRepo(tmp_path).describe()


def test_git_missing_from_path_makes_the_repo_unavailable(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RepoUnavailable):
        LocalGitRepo(repo).describe()


class Down:
    def __getattr__(self, name: str) -> Any:
        def fail(*args: Any) -> Any:
            raise RepoUnavailable("primary down")

        return fail


class Missing:
    def __getattr__(self, name: str) -> Any:
        def fail(*args: Any) -> Any:
            raise ToolError("no such file")

        return fail


def test_fallback_repo(repo: Path) -> None:
    local = LocalGitRepo(repo)
    fallback = FallbackRepo(Down(), local)
    assert fallback.describe()["backend"] == "local git"
    assert "MIN_SCORE = 0.9" in fallback.read("apps/rag/config.py")
    assert fallback.blame("apps/rag/config.py", 10, 10)[0]["author"] == "Dana"
    assert len(fallback.log(None, 5)) == 2
    assert fallback.show(fallback.log(None, 1)[0]["sha"])["author"] == "Dana"
    asks_local = FallbackRepo(Missing(), local)  # GitHub does not know it: ask the clone
    assert "MIN_SCORE = 0.9" in asks_local.read("apps/rag/config.py")
    with pytest.raises(ToolError, match="no file 'x' at HEAD"):  # both failed: local's error
        asks_local.read("x")


def test_a_ref_pins_the_revision(repo: Path) -> None:
    old = RepoTools(LocalGitRepo(repo, ref="HEAD~1"))
    out = old.fetch_source(FetchSourceArgs(path="apps/rag/config.py", line=10, context=0))
    assert out["lines"] == ["   10  MIN_SCORE = 0.2"]
    assert [c["subject"] for c in old.recent_commits(RecentCommitsArgs())["commits"]] == [
        "initial import"
    ]
    with pytest.raises(ValueError, match="invalid ref"):
        LocalGitRepo(repo, ref="--output=x")
    with pytest.raises(ValueError, match="invalid ref"):
        LocalGitRepo(repo, ref="a..b")


def test_line_numbers_match_git_with_form_feeds(repo: Path) -> None:
    _write(repo / "ff.txt", "one\fstill one\ntwo\x1cstill two\nthree\n")
    _git(repo, "add", "ff.txt")
    _git(repo, "commit", "-qm", "ff", date="2026-11-25T10:00:00+00:00")
    tools = _tools(repo)
    src = tools.fetch_source(FetchSourceArgs(path="ff.txt"))
    assert src["total_lines"] == 3 and src["lines"][2] == "    3  three"
    blame = tools.git_blame(GitBlameArgs(path="ff.txt", start_line=1, end_line=3))["lines"]
    assert [b["line"] for b in blame] == [1, 2, 3]
    assert blame[1]["text"] == "two\x1cstill two"


def test_merge_commits_show_their_first_parent_changes(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "side")
    _write(repo / "side.txt", "side\n")
    _git(repo, "add", "side.txt")
    _git(repo, "commit", "-qm", "side work", date="2026-11-25T10:00:00+00:00")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side",
         date="2026-11-25T11:00:00+00:00")  # fmt: skip
    tools = _tools(repo)
    merge = tools.recent_commits(RecentCommitsArgs(limit=1))["commits"][0]
    assert merge["subject"] == "merge side" and merge["files"] == ["side.txt"]
    shown = tools.show_commit(ShowCommitArgs(commit=merge["sha"]))
    assert shown["files"] == [{"status": "A", "path": "side.txt"}] and "+side" in shown["diff"]


def test_read_refuses_trees_and_huge_files(repo: Path) -> None:
    tools = _tools(repo)
    with pytest.raises(ToolError, match="is a tree, not a file"):
        tools.fetch_source(FetchSourceArgs(path="apps"))
    _write(repo / "big.txt", "x" * 1_100_000)
    _git(repo, "add", "big.txt")
    _git(repo, "commit", "-qm", "big", date="2026-11-25T10:00:00+00:00")
    with pytest.raises(ToolError, match="too large"):
        tools.fetch_source(FetchSourceArgs(path="big.txt"))


def test_fetch_source_rejects_contradictory_ranges(repo: Path) -> None:
    tools = _tools(repo)
    with pytest.raises(ToolError, match="either line"):
        tools.fetch_source(FetchSourceArgs(path="README.md", line=1, start_line=1))
    with pytest.raises(ToolError, match="end_line must be >= start_line"):
        tools.fetch_source(FetchSourceArgs(path="README.md", start_line=5, end_line=2))


def test_git_errors_hide_local_paths(repo: Path) -> None:
    with pytest.raises(ToolError) as exc:
        LocalGitRepo(repo).blame("apps/rag/config.py", 900, 901)
    assert str(repo) not in str(exc.value)


def test_blame_stays_within_budget_and_says_where_to_continue() -> None:
    from rca_agent.tools.repo import compact_blame

    rows = [{"line": n, "commit": "a" * 40, "author": "Ann", "date": "d", "summary": "s",
             "text": "x" * 290} for n in range(1, 121)]  # fmt: skip
    out = compact_blame("f.py", rows, requested_end=120)
    assert 0 < len(out["lines"]) < 120 and len(out["commits"]) == 1
    last = out["lines"][-1]["line"]
    assert out["note"].endswith(f"from line {last + 1} for more")
    assert "note" in compact_blame("f.py", rows[:3], requested_end=500)  # line cap hit


def test_lone_carriage_returns_do_not_shift_line_numbers(repo: Path) -> None:
    (repo / "cr.txt").write_bytes(b"one\rstill one\ntwo\nthree\n")
    _git(repo, "add", "cr.txt")
    _git(repo, "commit", "-qm", "cr", date="2026-11-25T10:00:00+00:00")
    tools = _tools(repo)
    src = tools.fetch_source(FetchSourceArgs(path="cr.txt"))
    assert src["total_lines"] == 3 and src["lines"][1] == "    2  two"
    blame = tools.git_blame(GitBlameArgs(path="cr.txt", start_line=1, end_line=3))["lines"]
    assert [b["line"] for b in blame] == [1, 2, 3] and blame[2]["text"] == "three"


def test_git_errors_never_show_the_local_path(tmp_path: Path) -> None:
    plain = tmp_path / "not-a-repo-dir"
    plain.mkdir()
    repo = LocalGitRepo(plain)
    assert repo._redact(f"fatal: {plain.as_posix()}/x and {plain}") == "fatal: <repo>/x and <repo>"


class _Flaky:
    def __init__(self, exc: Exception) -> None:
        self.exc, self.calls = exc, 0

    def read(self, path: str) -> str:
        self.calls += 1
        raise self.exc


class _Local:
    def read(self, path: str) -> str:
        return "local"


def test_fallback_skips_an_unavailable_primary_for_a_while() -> None:
    from rca_agent.tools.repo import FallbackRepo, RepoUnavailable

    primary = _Flaky(RepoUnavailable("down"))
    repo = FallbackRepo(primary, _Local(), cooldown_s=60)  # type: ignore[arg-type]
    assert repo.read("a") == "local" and repo.read("b") == "local"
    assert primary.calls == 1
    flaky = _Flaky(ToolError("not found"))
    repo = FallbackRepo(flaky, _Local())  # type: ignore[arg-type]
    assert repo.read("a") == "local" and repo.read("b") == "local"
    assert flaky.calls == 2  # a 404 is per-call, not a reason to stop asking


def test_fallback_survives_an_unexpected_primary_payload() -> None:
    from rca_agent.tools.repo import FallbackRepo

    repo = FallbackRepo(_Flaky(KeyError("author")), _Local())  # type: ignore[arg-type]
    assert repo.read("a") == "local"
