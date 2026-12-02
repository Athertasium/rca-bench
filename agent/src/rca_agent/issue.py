"""Draft a GitHub issue from an RCA report; post it only when a person says so.

`draft_issue` is pure: report -> title + markdown in which the root cause, every evidence
claim and every hypothesis name the spans that show them. Posting (`post_issue`) is fail
closed. It needs all of:
    - a report whose citations were checked against the trace (`verified`)
    - a target repo equal to $GITHUB_SANDBOX_REPO, and a token
    - a person at a terminal who saw the draft and typed the repo name
The text that is approved is the text that is sent (hand edits to the local file are not).
A trace that already has an open issue (marker comment on the last line of the body, newest
100 open issues) is not posted again.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from rca_agent.markdown import block, code, inline, one_line, unlinked
from rca_agent.report import (
    Culprit,
    Hypothesis,
    RcaReport,
    ReportError,
    parse_report,
    parse_report_schema_only,
)
from rca_agent.tools.base import ToolError, clip
from rca_agent.tools.github import API_URL, GitHubConfig, GitHubRepo
from rca_agent.tools.repo import RepoUnavailable

MAX_BODY = 60_000  # GitHub's limit is 65536
MAX_TITLE_CAUSE = 100
MAX_TITLE_SERVICE = 60
DERIVED = ("category", "confidence")  # computed fields of a dumped report
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/(?!\.{1,2}$)[A-Za-z0-9._-]+")


class PostRefusedError(Exception):
    """The issue was not posted; the message says why."""


@dataclass(frozen=True)
class IssueDraft:
    title: str
    body: str
    trace_id: str
    verified: bool  # cited spans were checked against the trace

    def to_markdown(self) -> str:
        return f"# {inline(self.title)}\n\n{self.body}"


def stored_report(result: Any) -> dict[str, Any]:
    """The submittable report in an investigation result (`rca-agent investigate --out`)."""
    if not isinstance(result, Mapping):
        raise ReportError(["result: must be a JSON object"])
    if result.get("status") != "reported" or not isinstance(result.get("report"), Mapping):
        raise ReportError([f"result: no report to draft from (status {result.get('status')!r})"])
    report = {k: v for k, v in result["report"].items() if k not in DERIVED}
    parse_report_schema_only(report)
    return report


def marker(trace_id: str) -> str:
    return f"<!-- rca-agent trace={trace_id} -->"


def _cite(span_ids: tuple[str, ...]) -> str:
    return "(spans: " + ", ".join(f"`{s}`" for s in span_ids) + ")"


def _culprit(culprit: Culprit) -> str:
    fields = (
        ("span", culprit.span_name),
        ("span id", culprit.span_id),
        ("file", culprit.file),
        ("symbol", culprit.symbol),
        ("config", culprit.config_key),
        ("commit", culprit.commit),
    )
    return ", ".join(f"{label} {code(value)}" for label, value in fields if value)


def _hypothesis(rank: int, hyp: Hypothesis) -> str:
    return (
        f"{rank}. **{hyp.category}** ({hyp.confidence:.0%}): {inline(hyp.statement)} "
        f"{_cite(hyp.span_ids)}\n   - Culprit: {_culprit(hyp.culprit)}"
    )


def _span_index(report: RcaReport, spans: Mapping[str, str], shown: int) -> list[str]:
    cited = [s for e in report.evidence[:shown] for s in e.span_ids]
    cited += [s for h in report.top3 for s in h.span_ids]
    cited += [h.culprit.span_id for h in report.top3 if h.culprit.span_id]
    return [
        f"- `{s}` {code(spans[s], 80) if s in spans else '(name unknown)'}"
        for s in dict.fromkeys(cited)
    ]


def _facts(report: RcaReport, service: str | None, revision: str | None) -> str:
    facts = [f"- Trace: `{report.trace_id}`"]
    if service:
        facts.append(f"- Service: {code(service)}")
    if revision:
        facts.append(f"- Deployed revision: {code(revision)}")
    facts.append(f"- Category: **{report.category}**, confidence {report.confidence:.0%}")
    return "\n".join(facts)


def _evidence(report: RcaReport, shown: int) -> str:
    lines = [f"- {inline(e.claim)} {_cite(e.span_ids)}" for e in report.evidence[:shown]]
    if shown < len(report.evidence):
        lines.append(f"- …{len(report.evidence) - shown} more claims in the report JSON")
    return "\n".join(lines)


def _body(
    report: RcaReport, spans: Mapping[str, str], facts: str, verified: bool, shown: int
) -> str:
    lead = report.top3[0]
    checked = (
        "Every cited span id was checked to exist in the trace."
        if verified
        else "**Unverified draft: the cited span ids were not checked against the trace.**"
    )
    hypotheses = "\n".join(_hypothesis(i, h) for i, h in enumerate(report.top3, 1))
    sections = [
        facts,
        f"## Root cause\n\n{block(report.root_cause)}\n\n{_cite(lead.span_ids)}\n\n"
        f"Culprit: {_culprit(lead.culprit)}",
        f"## Evidence\n\n{_evidence(report, shown)}",
        f"## Suggested fix\n\n{block(report.suggested_fix)}",
        f"## Hypotheses considered\n\n{hypotheses}",
        "## Cited spans\n\n" + "\n".join(_span_index(report, spans, shown)),
        f"---\n\nDrafted by rca-agent (AI-generated; review before acting). {checked}",
        marker(report.trace_id),
    ]
    return "\n\n".join(sections) + "\n"


def _clip_words(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit].rsplit(' ', 1)[0]}…"


def draft_issue(
    report: RcaReport,
    *,
    spans: Mapping[str, str] | None,
    service: str | None = None,
    revision: str | None = None,
) -> IssueDraft:
    """Citations are checked here against `spans` ({span_id: name} of the trace; ReportError
    when one is wrong); None = trace not at hand, the draft is unverified.
    Trailing evidence is left out (and counted) when the body would be too long."""
    verified = spans is not None
    if spans is not None:
        dumped = report.model_dump(mode="json", exclude=set(DERIVED))
        report = parse_report(dumped, trace_id=report.trace_id, spans=spans)
    cause = unlinked(_clip_words(one_line(report.root_cause), MAX_TITLE_CAUSE))
    name = unlinked(_clip_words(one_line(service), MAX_TITLE_SERVICE)) if service else "trace"
    facts = _facts(report, service, revision)
    for shown in range(len(report.evidence), -1, -1):
        body = _body(report, spans or {}, facts, verified, shown)
        if len(body) <= MAX_BODY:
            break
    return IssueDraft(f"[RCA] {name}: {cause}", body, report.trace_id, verified)


def check_target(repo: str, sandbox: str, token: str) -> None:
    """Refuse any repo but the configured sandbox."""
    if not _REPO.fullmatch(repo):
        raise PostRefusedError(f"not an OWNER/NAME repository: {repo!r}")
    if not sandbox:
        raise PostRefusedError("$GITHUB_SANDBOX_REPO is not set")
    if repo.lower() != sandbox.strip().lower():
        raise PostRefusedError(f"{repo} is not the sandbox repo ($GITHUB_SANDBOX_REPO)")
    if not token:
        raise PostRefusedError("$GITHUB_TOKEN is not set")


def _existing(github: GitHubRepo, path: str, trace_id: str) -> str | None:
    issues = github.request(f"{path}/issues?state=open&per_page=100")
    if not isinstance(issues, list):
        raise ToolError("unexpected answer from GitHub listing issues")
    for issue in issues:
        body = str(issue.get("body") or "") if isinstance(issue, Mapping) else ""
        # the last line only: quoted report text could contain another trace's marker
        if body.rstrip().rsplit("\n", 1)[-1] == marker(trace_id):
            return str(issue.get("html_url"))
    return None


def _create(github: GitHubRepo, path: str, draft: IssueDraft) -> str:
    try:
        created = github.request(f"{path}/issues", {"title": draft.title, "body": draft.body})
    except RepoUnavailable as err:  # e.g. a timeout after GitHub accepted it: never retried
        raise PostRefusedError(f"{err}; check the repo before retrying, it may exist") from err
    except ToolError as err:
        raise PostRefusedError(clip(str(err), 300)) from err
    url = created.get("html_url") if isinstance(created, Mapping) else None
    return str(url or "(created, but GitHub returned no URL)")


def post_issue(
    draft: IssueDraft,
    repo: str,
    *,
    sandbox: str,
    token: str,
    approve: Callable[[IssueDraft, str, str], bool],
    api_url: str = API_URL,
) -> str:
    """Post `draft` after `approve(draft, repo, visibility)`; returns the issue's URL."""
    check_target(repo, sandbox, token)
    if not draft.verified:
        raise PostRefusedError("the draft's citations were not checked against the trace")
    owner, name = repo.split("/")
    github = GitHubRepo(GitHubConfig(owner, name, "HEAD", token, api_url=api_url))
    path = f"/repos/{owner}/{name}"
    try:
        info = github.request(path)
        existing = _existing(github, path, draft.trace_id)
    except ToolError as err:
        raise PostRefusedError(f"cannot read {repo}: {err}") from err
    if existing:
        raise PostRefusedError(f"this trace already has an open issue: {existing}")
    private = isinstance(info, Mapping) and info.get("private") is True
    if not approve(draft, repo, "private" if private else "PUBLIC"):
        raise PostRefusedError("not approved")
    return _create(github, path, draft)
