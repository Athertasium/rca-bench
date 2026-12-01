"""The RCA agent's tools, assembled for one investigation (one trace, one repository)."""

from __future__ import annotations

from pathlib import Path

from rca_agent.tools.base import Tool, ToolBox, ToolError, ToolResult
from rca_agent.tools.github import GitHubConfig, GitHubRepo
from rca_agent.tools.repo import (
    FallbackRepo,
    FetchSourceArgs,
    GitBlameArgs,
    LocalGitRepo,
    RecentCommitsArgs,
    Repo,
    RepoTools,
    ShowCommitArgs,
)
from rca_agent.tools.traces import (
    DeployMetaArgs,
    GetLogsArgs,
    GetSpanArgs,
    GetTraceArgs,
    QueryClient,
    SearchSpansArgs,
    TraceTools,
)

__all__ = [
    "GitHubConfig",
    "Tool",
    "ToolBox",
    "ToolError",
    "ToolResult",
    "build_toolbox",
    "make_repo",
]


def make_repo(local_path: Path | None = None, github: GitHubConfig | None = None) -> Repo:
    """GitHub with the local clone as fallback, or whichever one is configured."""
    if github is not None and local_path is not None:
        return FallbackRepo(GitHubRepo(github), LocalGitRepo(local_path))
    if github is not None:
        return GitHubRepo(github)
    if local_path is not None:
        return LocalGitRepo(local_path)
    raise ValueError("configure a local clone, GitHub, or both")


def build_toolbox(query: QueryClient, trace_id: str, repo: Repo) -> ToolBox:
    traces = TraceTools(query, trace_id)
    code = RepoTools(repo)
    return ToolBox(
        [
            Tool(
                "get_trace",
                "The span tree of a trace (default: the one under investigation), depth-first. "
                "Per span: status, timing (ms from trace start), typed facts (errors, HTTP "
                "status, model, tool, code location) and short attributes; long attributes "
                "are listed under omitted_attributes - read them with get_span.",
                GetTraceArgs,
                traces.get_trace,
            ),
            Tool(
                "get_span",
                "Everything about one span: all attributes (prompts and completions "
                "included), resource attributes, and events such as exceptions with stack "
                "traces.",
                GetSpanArgs,
                traces.get_span,
            ),
            Tool(
                "search_spans",
                "Find spans across traces by service, name, status, error/exception type, "
                "HTTP status, model, tool, deployment, version, duration or exact attribute "
                "values. Useful to see whether a failure is new or also in other traces.",
                SearchSpansArgs,
                traces.search_spans,
            ),
            Tool(
                "get_logs",
                "Log records of a trace (optionally one span, minimum severity), oldest first. "
                "Warnings often explain failures that never became span errors.",
                GetLogsArgs,
                traces.get_logs,
            ),
            Tool(
                "deploy_meta",
                "The trace's service version, deployment id, environment and git revision, "
                "compared with earlier traces of the same service: shows whether a deploy or "
                "revision change happened just before.",
                DeployMetaArgs,
                traces.deploy_meta,
            ),
            Tool(
                "fetch_source",
                "Source lines of a file at the deployed revision. Use a span's code location "
                "(code_filepath / code_lineno facts) to read the code behind it.",
                FetchSourceArgs,
                code.fetch_source,
            ),
            Tool(
                "git_blame",
                "Which commit last changed each line in a range (sha, author, date, summary).",
                GitBlameArgs,
                code.git_blame,
            ),
            Tool(
                "recent_commits",
                "The latest commits (optionally only those touching a path), newest first, "
                "with the files each changed.",
                RecentCommitsArgs,
                code.recent_commits,
            ),
            Tool(
                "show_commit",
                "A commit's message, changed files and diff.",
                ShowCommitArgs,
                code.show_commit,
            ),
        ]
    )
