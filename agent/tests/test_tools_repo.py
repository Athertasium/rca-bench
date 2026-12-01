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
        ["git", *args]  # noqa: S607, cwd=repo, env=env, capture_output=True, text=True, check=True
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
    assert first["summary"] == "initial import" and first["text"] == "line 9"
    assert changed["author"] == "Dana" and changed["summary"] == "tune: tighten threshold"
    assert changed["date"] == "2026-11-24T20:22:00+00:00" and changed["line"] == 10
    assert changed["commit"] == _git(repo, "rev-parse", "HEAD").strip()
    with pytest.raises(ToolError, match="end_line must be >= start_line"):
        _tools(repo).git_blame(GitBlameArgs(path="apps/rag/config.py", start_line=5, end_line=4))


def test_recent_commits_and_show_commit(repo: Path) -> None:
    tools = _tools(repo)
    out = tools.recent_commits(RecentCommitsArgs())
    assert [c["subject"] for c in out["commits"]] == ["tune: tighten threshold", "initial import"]
    assert out["commits"][0]["files"] == ["apps/rag/config.py"]
    assert out["repo"] == {"backend": "local git", "head": out["commits"][0]["sha"]}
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
    fallback = FallbackRepo(Down(), local)  # type: ignore[arg-type]
    assert fallback.describe()["backend"] == "local git"
    assert "MIN_SCORE = 0.9" in fallback.read("apps/rag/config.py")
    assert fallback.blame("apps/rag/config.py", 10, 10)[0]["author"] == "Dana"
    assert len(fallback.log(None, 5)) == 2
    assert fallback.show(fallback.log(None, 1)[0]["sha"])["author"] == "Dana"
    no_fallback = FallbackRepo(Missing(), local)  # type: ignore[arg-type]
    with pytest.raises(ToolError, match="no such file"):  # a real answer is not retried
        no_fallback.read("x")
