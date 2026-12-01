"""Source-code tools: fetch_source, git_blame, recent_commits, show_commit.

Backends implement `Repo` for one revision (`ref`, default HEAD - set it to the deployed
revision). LocalGitRepo reads committed content of a local clone (`git show
<ref>:<path>`, so a path can never escape the repository); GitHubRepo reads the same
through the GitHub API. FallbackRepo tries GitHub first and asks the local clone whenever
GitHub cannot answer (unavailable, or does not know the file/commit - fault commits may
exist only locally).

Arguments are validated before reaching git: repo-relative paths, hex commit ids (an id
like `--output=x` would otherwise be an option injection), `--end-of-options` before
revisions. Git errors never show local paths.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Protocol

from pydantic import AfterValidator, Field, StringConstraints

from rca_agent.tools.base import ToolError, ToolInput, clip

MAX_LINES = 120
MAX_LINE_CHARS = 300
MAX_DIFF_CHARS = 8000
MAX_FILES = 30
MAX_BLOB_BYTES = 1_000_000
MAX_MESSAGE_CHARS = 2000
MAX_SUBJECT_CHARS = 200
MAX_PATH_CHARS = 200
BLAME_BUDGET_CHARS = 10_000
PRIMARY_COOLDOWN_S = 120.0  # after the primary is unavailable, go straight to fallback
GIT_TIMEOUT_S = 20
_REF = re.compile(r"[0-9A-Za-z][0-9A-Za-z._/~^-]{0,199}")  # names, SHAs, HEAD~1, x^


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


def lines_of(text: str) -> list[str]:
    """Lines as git counts them: split on "\\n" only (not on form feeds etc.)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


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
    def __init__(self, path: Path, ref: str = "HEAD") -> None:
        if not _REF.fullmatch(ref) or ".." in ref:
            raise ValueError(f"invalid ref {ref!r}")
        self.path = path
        self.ref = ref

    def _git(self, *args: str) -> str:
        try:
            out = subprocess.run(  # noqa: S603 - argv list, validated arguments
                ["git", "-C", str(self.path), *args],  # noqa: S607 - git from PATH
                env=_git_env(),
                capture_output=True,  # bytes: text mode would turn a lone \r into \n
                timeout=GIT_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as err:
            raise RepoUnavailable(f"git failed: {type(err).__name__}") from err
        if out.returncode != 0:
            message = self._redact(out.stderr.decode("utf-8", "replace").strip())
            message = message or f"git {args[0]} failed"
            if "not a git repository" in message:
                raise RepoUnavailable("the local clone is not a git repository")
            raise ToolError(clip(message, 500))
        return out.stdout.decode("utf-8", "replace")

    def _redact(self, text: str) -> str:
        """Local paths out of git messages (git prints forward slashes on Windows too)."""
        variants = {str(self.path), self.path.as_posix()}
        try:
            resolved = self.path.resolve()
            variants |= {str(resolved), resolved.as_posix()}
        except OSError:
            pass
        for variant in sorted(variants, key=len, reverse=True):
            text = text.replace(variant, "<repo>")
        return text

    def _commit(self, rev: str) -> str:
        return f"{rev}^{{commit}}"

    def describe(self) -> dict[str, Any]:
        head = self._git("rev-parse", "--verify", "--end-of-options", self._commit(self.ref))
        return {"backend": "local git", "ref": self.ref, "head": head.strip()}

    def read(self, path: str) -> str:
        spec = f"{self.ref}:{path}"
        try:
            kind = self._git("cat-file", "-t", spec).strip()
        except RepoUnavailable:
            raise
        except ToolError as err:
            raise ToolError(f"no file {path!r} at {self.ref}") from err
        if kind != "blob":
            raise ToolError(f"{path!r} is a {kind}, not a file")
        size = int(self._git("cat-file", "-s", spec).strip())
        if size > MAX_BLOB_BYTES:
            raise ToolError(f"{path!r} is {size} bytes; too large to read")
        return self._git("cat-file", "blob", spec)

    def blame(self, path: str, start: int, end: int) -> list[dict[str, Any]]:
        out = self._git("blame", "--porcelain", "-L", f"{start},{end}", self.ref, "--", path)
        return _parse_porcelain_blame(out)

    def log(self, path: str | None, limit: int) -> list[dict[str, Any]]:
        args = ["log", f"-n{limit}", "--diff-merges=first-parent", "--name-only",
                "--format=%x1e%H%x1f%an%x1f%aI%x1f%s", "--end-of-options", self.ref]  # fmt: skip
        if path:
            args += ["--", path]
        commits = []
        for record in self._git(*args).split("\x1e")[1:]:
            head, _, names = record.partition("\n")
            sha, author, date, subject = head.split("\x1f", 3)
            files = [clip(f, MAX_PATH_CHARS) for f in names.split("\n") if f]
            commits.append(
                {"sha": sha, "author": author, "date": date,
                 "subject": clip(subject, MAX_SUBJECT_CHARS),
                 "files": files[:MAX_FILES], "files_total": len(files)}
            )  # fmt: skip
        return commits

    def show(self, commit: str) -> dict[str, Any]:
        rev = self._commit(commit)
        flags = ["--no-color", "--no-ext-diff", "--no-textconv", "--diff-merges=first-parent"]
        meta = self._git("show", "-s", "--format=%H%x1f%an%x1f%aI%x1f%B", "--end-of-options", rev)
        sha, author, date, message = meta.split("\x1f", 3)
        status = self._git("show", "--format=", "--name-status", *flags, "--end-of-options", rev)
        diff = self._git("show", "--format=", "--patch", "--unified=3", *flags,
                         "--end-of-options", rev)  # fmt: skip
        files = [
            {"status": parts[0], "path": clip(parts[-1], MAX_PATH_CHARS)}
            for parts in (line.split("\t") for line in status.split("\n") if line)
        ]
        return {"sha": sha.strip(), "author": author, "date": date,
                "message": clip(message.strip(), MAX_MESSAGE_CHARS),
                "files": files[:MAX_FILES], "files_total": len(files),
                "diff": clip(diff, MAX_DIFF_CHARS)}  # fmt: skip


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
    for raw in out.split("\n"):  # not splitlines(): content may contain \f, \v, \x1c...
        if raw.startswith("\t"):
            info = commits.get(sha, {})
            lines.append(
                {"line": line_no, "commit": sha, "author": info.get("author"),
                 "date": _iso(info.get("author-time")), "summary": info.get("summary"),
                 "text": clip(raw[1:].removesuffix("\r"), MAX_LINE_CHARS)}
            )  # fmt: skip
            continue
        header = _BLAME_HEADER.match(raw)
        if header:
            sha, line_no = header[1], int(header[2])
            commits.setdefault(sha, {})
        elif sha and raw:
            key, _, value = raw.partition(" ")
            commits[sha][key] = value
    return lines


# --- fallback -----------------------------------------------------------------------------


class FallbackRepo:
    """Ask `primary`; when it cannot answer (unavailable, or does not know the file or
    commit), ask `fallback`. If both fail, the fallback's error is reported."""

    def __init__(
        self, primary: Repo, fallback: Repo, cooldown_s: float = PRIMARY_COOLDOWN_S
    ) -> None:
        self.primary, self.fallback = primary, fallback
        self.cooldown_s = cooldown_s
        self._skip_primary_until = 0.0

    def _call(self, method: str, *args: Any) -> Any:
        if time.monotonic() >= self._skip_primary_until:
            try:
                return getattr(self.primary, method)(*args)
            except RepoUnavailable:  # don't wait for a dead primary on every call
                self._skip_primary_until = time.monotonic() + self.cooldown_s
            except (ToolError, KeyError, TypeError, ValueError):  # incl. unexpected payloads
                pass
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


def compact_blame(path: str, rows: list[dict[str, Any]], requested_end: int) -> dict[str, Any]:
    """Per-line {line, commit, text} plus one entry per commit, within a char budget."""
    commits: dict[str, dict[str, Any]] = {}
    lines: list[dict[str, Any]] = []
    used = 0
    for row in rows:
        entry = {"line": row["line"], "commit": row["commit"], "text": row["text"]}
        size = len(row["text"]) + 70
        if row["commit"] not in commits:
            size += 150
        if used + size > BLAME_BUDGET_CHARS:
            break
        used += size
        lines.append(entry)
        commits.setdefault(
            row["commit"],
            {"author": row.get("author"), "date": row.get("date"),
             "summary": clip(str(row.get("summary") or ""), MAX_SUBJECT_CHARS)},
        )  # fmt: skip
    out: dict[str, Any] = {"path": path, "commits": commits, "lines": lines}
    if lines and lines[-1]["line"] < requested_end:  # line cap or char budget hit
        last = lines[-1]["line"]
        out["note"] = f"shown up to line {last}; ask again from line {last + 1} for more"
    return out


# --- tool inputs + handlers ---------------------------------------------------------------


class FetchSourceArgs(ToolInput):
    path: RepoPath = Field(description="repo-relative, e.g. a span's code_filepath fact")
    line: int | None = Field(default=None, ge=1, description="center the window on this line")
    context: int = Field(default=20, ge=0, le=60, description="lines before/after `line`")
    start_line: int | None = Field(default=None, ge=1, description="or an explicit range")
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
        if args.line is not None and (args.start_line or args.end_line):
            raise ToolError("give either line (+ context) or start_line/end_line, not both")
        if args.start_line and args.end_line and args.end_line < args.start_line:
            raise ToolError("end_line must be >= start_line")
        lines = lines_of(self.repo.read(args.path))
        if args.line is not None:
            start, end = args.line - args.context, args.line + args.context
        else:
            start = args.start_line or 1
            end = args.end_line or start + MAX_LINES - 1
        start = max(1, start)
        if lines and start > len(lines):
            raise ToolError(f"{args.path} has only {len(lines)} lines")
        end = min(len(lines), end, start + MAX_LINES - 1)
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
        return compact_blame(args.path, self.repo.blame(args.path, args.start_line, end),
                             requested_end=args.end_line)  # fmt: skip

    def recent_commits(self, args: RecentCommitsArgs) -> dict[str, Any]:
        return {"repo": self.repo.describe(), "path": args.path,
                "commits": self.repo.log(args.path, args.limit)}  # fmt: skip

    def show_commit(self, args: ShowCommitArgs) -> dict[str, Any]:
        return self.repo.show(args.commit.lower())
