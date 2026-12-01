"""Source-code tools: fetch_source, git_blame, recent_commits, show_commit.

Backends implement `Repo`. LocalGitRepo reads a local clone at HEAD (committed content
only, via `git show HEAD:<path>`, so a path can never escape the repository); GitHubRepo
reads the same through the GitHub REST/GraphQL API. FallbackRepo tries GitHub first and
falls back to local git when GitHub is unavailable (no token, rate limited, offline).

Arguments are validated before reaching git: repo-relative paths, hex commit ids (an id
like `--output=x` would otherwise be an option injection).
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Protocol

from pydantic import AfterValidator, Field, StringConstraints

from rca_agent.tools.base import ToolError, ToolInput, clip

MAX_LINES = 200
MAX_LINE_CHARS = 400
MAX_DIFF_CHARS = 8000
GIT_TIMEOUT_S = 20


class RepoUnavailable(ToolError):  # noqa: N818 - reads as a state, like ToolError's subclasses
    """The backend cannot be used right now (a fallback may take over)."""


def _repo_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or value.startswith("-")
        or "\\" in value
        or ":" in value
        or path.is_absolute()
        or ".." in path.parts
        or str(path) != value
        or value == "."
    ):
        raise ValueError(f"path must be repo-relative with forward slashes: {value!r}")
    return value


RepoPath = Annotated[str, StringConstraints(max_length=500), AfterValidator(_repo_path)]
CommitId = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{4,40}$")]


class Repo(Protocol):
    def describe(self) -> dict[str, Any]: ...
    def read(self, path: str) -> str: ...
    def blame(self, path: str, start: int, end: int) -> list[dict[str, Any]]: ...
    def log(self, path: str | None, limit: int) -> list[dict[str, Any]]: ...
    def show(self, commit: str) -> dict[str, Any]: ...


# --- local git ----------------------------------------------------------------------------


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"}
    env |= {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "core.quotePath",
        "GIT_CONFIG_VALUE_0": "false",
    }
    return env


class LocalGitRepo:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _git(self, *args: str) -> str:
        try:
            out = subprocess.run(  # noqa: S603 - argv list, validated arguments
                ["git", "-C", str(self.path), *args],  # noqa: S607 - git from PATH
                env=_git_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=GIT_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as err:
            raise RepoUnavailable(f"git failed: {err}") from err
        if out.returncode != 0:
            raise ToolError(clip(out.stderr.strip() or f"git {args[0]} failed", 500))
        return out.stdout

    def describe(self) -> dict[str, Any]:
        return {"backend": "local git", "head": self._git("rev-parse", "HEAD").strip()}

    def read(self, path: str) -> str:
        try:
            return self._git("show", f"HEAD:{path}")
        except RepoUnavailable:
            raise
        except ToolError as err:
            raise ToolError(f"no file {path!r} at HEAD") from err

    def blame(self, path: str, start: int, end: int) -> list[dict[str, Any]]:
        out = self._git("blame", "--porcelain", "-L", f"{start},{end}", "HEAD", "--", path)
        return _parse_porcelain_blame(out)

    def log(self, path: str | None, limit: int) -> list[dict[str, Any]]:
        args = ["log", f"-n{limit}", "--format=%x1e%H%x1f%an%x1f%aI%x1f%s", "--name-only", "HEAD"]
        if path:
            args += ["--", path]
        commits = []
        for record in self._git(*args).split("\x1e")[1:]:
            head, _, files = record.partition("\n")
            sha, author, date, subject = head.split("\x1f", 3)
            commits.append(
                {"sha": sha, "author": author, "date": date, "subject": subject,
                 "files": [f for f in files.splitlines() if f]}
            )  # fmt: skip
        return commits

    def show(self, commit: str) -> dict[str, Any]:
        meta = self._git("show", "-s", "--format=%H%x1f%an%x1f%aI%x1f%B", commit, "--")
        sha, author, date, message = meta.split("\x1f", 3)
        status = self._git("show", "--format=", "--name-status", commit, "--")
        diff = self._git("show", "--format=", "--patch", "--no-color", "--unified=3", commit, "--")
        files = [
            {"status": parts[0], "path": parts[-1]}
            for parts in (line.split("\t") for line in status.splitlines() if line)
        ]
        return {"sha": sha.strip(), "author": author, "date": date, "message": message.strip(),
                "files": files, "diff": clip(diff, MAX_DIFF_CHARS)}  # fmt: skip


def _iso(epoch: str | None) -> str | None:
    """Porcelain blame's author-time (epoch seconds) as ISO 8601 UTC."""
    if not epoch or not epoch.isdigit():
        return None
    return datetime.fromtimestamp(int(epoch), UTC).isoformat()


_BLAME_HEADER = re.compile(r"^([0-9a-f]{40}) \d+ (\d+)")


def _parse_porcelain_blame(out: str) -> list[dict[str, Any]]:
    commits: dict[str, dict[str, str]] = {}
    lines: list[dict[str, Any]] = []
    sha, line_no = "", 0
    for raw in out.splitlines():
        header = _BLAME_HEADER.match(raw)
        if header:
            sha, line_no = header[1], int(header[2])
            commits.setdefault(sha, {})
        elif raw.startswith("\t"):
            info = commits[sha]
            lines.append(
                {"line": line_no, "commit": sha, "author": info.get("author"),
                 "date": _iso(info.get("author-time")), "summary": info.get("summary"),
                 "text": clip(raw[1:], MAX_LINE_CHARS)}
            )  # fmt: skip
        elif sha:
            key, _, value = raw.partition(" ")
            commits[sha][key] = value
    return lines


# --- fallback -----------------------------------------------------------------------------


class FallbackRepo:
    """Use `primary`; when it is unavailable, use `fallback` (and say so in describe)."""

    def __init__(self, primary: Repo, fallback: Repo) -> None:
        self.primary, self.fallback = primary, fallback

    def _call(self, method: str, *args: Any) -> Any:
        try:
            return getattr(self.primary, method)(*args)
        except RepoUnavailable:
            return getattr(self.fallback, method)(*args)

    def describe(self) -> dict[str, Any]:
        result: dict[str, Any] = self._call("describe")
        return result

    def read(self, path: str) -> str:
        result: str = self._call("read", path)
        return result

    def blame(self, path: str, start: int, end: int) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._call("blame", path, start, end)
        return result

    def log(self, path: str | None, limit: int) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._call("log", path, limit)
        return result

    def show(self, commit: str) -> dict[str, Any]:
        result: dict[str, Any] = self._call("show", commit)
        return result


# --- tool inputs + handlers ---------------------------------------------------------------


class FetchSourceArgs(ToolInput):
    path: RepoPath = Field(description="repo-relative, e.g. a span's code.file.path")
    line: int | None = Field(default=None, ge=1, description="center the window on this line")
    context: int = Field(default=20, ge=0, le=100, description="lines before/after `line`")
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class GitBlameArgs(ToolInput):
    path: RepoPath
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class RecentCommitsArgs(ToolInput):
    path: RepoPath | None = Field(default=None, description="only commits touching this path")
    limit: int = Field(default=10, ge=1, le=30)


class ShowCommitArgs(ToolInput):
    commit: CommitId = Field(description="commit SHA (at least 4 hex digits)")


class RepoTools:
    def __init__(self, repo: Repo) -> None:
        self.repo = repo

    def fetch_source(self, args: FetchSourceArgs) -> dict[str, Any]:
        lines = self.repo.read(args.path).splitlines()
        if args.line is not None:
            start, end = args.line - args.context, args.line + args.context
        else:
            start, end = (
                args.start_line or 1,
                args.end_line or (args.start_line or 1) + MAX_LINES - 1,
            )
        start = max(1, start)
        end = min(len(lines), end, start + MAX_LINES - 1)
        if lines and start > len(lines):
            raise ToolError(f"{args.path} has only {len(lines)} lines")
        return {
            "path": args.path,
            "total_lines": len(lines),
            "start_line": start,
            "end_line": end,
            "lines": [
                f"{n:>5}  {clip(lines[n - 1], MAX_LINE_CHARS)}" for n in range(start, end + 1)
            ],
        }

    def git_blame(self, args: GitBlameArgs) -> dict[str, Any]:
        if args.end_line < args.start_line:
            raise ToolError("end_line must be >= start_line")
        end = min(args.end_line, args.start_line + MAX_LINES - 1)
        return {"path": args.path, "lines": self.repo.blame(args.path, args.start_line, end)}

    def recent_commits(self, args: RecentCommitsArgs) -> dict[str, Any]:
        return {"repo": self.repo.describe(), "path": args.path,
                "commits": self.repo.log(args.path, args.limit)}  # fmt: skip

    def show_commit(self, args: ShowCommitArgs) -> dict[str, Any]:
        return self.repo.show(args.commit.lower())
