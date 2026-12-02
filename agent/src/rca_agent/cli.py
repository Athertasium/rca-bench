"""`rca-agent investigate TRACE_ID --repo PATH`: investigate one trace, print the result.
`rca-agent draft RESULT.json`: draft a GitHub issue (local markdown) from a result.

The result (JSON: status, report, steps, tool calls, cost, duration) goes to --out or
stdout; progress and warnings to stderr. Exit 0 = reported, 1 = no valid report,
2 = setup error (bad arguments, trace unreadable, missing credentials).

LLM: LLM_PROVIDER / LLM_MODEL / LLM_TIMEOUT_S / LLM_TOTAL_TIMEOUT_S / LLM_MAX_ATTEMPTS
(rca_llm), key from ANTHROPIC_API_KEY or OPENROUTER_API_KEY.
Query API: --query-url or $RCA_QUERY_URL. GitHub (optional,
--github OWNER/NAME): token from $GITHUB_TOKEN; the local clone stays the fallback.

draft re-checks the report's citations against the trace (--offline: skip the check) and
writes RESULT.issue.md. --post OWNER/NAME also posts it: only to $GITHUB_SANDBOX_REPO, and
only after a person at a terminal has typed the repo name (hand edits to the file are
not posted: the text shown is). Exit 0 = done, 1 = not posted,
2 = no draft.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

from rca_agent.context import TraceContext, load_trace_context
from rca_agent.issue import IssueDraft, PostRefusedError, draft_issue, post_issue, stored_report
from rca_agent.loop import Budget, Investigation, Investigator, dumps
from rca_agent.report import ReportError, parse_report, parse_report_schema_only
from rca_agent.telemetry import setup_tracing
from rca_agent.tools import GitHubConfig, ToolError, build_toolbox
from rca_agent.tools.github import GitHubRepo
from rca_agent.tools.repo import FallbackRepo, LocalGitRepo, Repo
from rca_agent.tools.traces import QueryClient
from rca_llm import LLMSettings, build_client

DEFAULT_QUERY_URL = "http://127.0.0.1:8001"


def _warn(message: str) -> None:
    print(f"rca-agent: {message}", file=sys.stderr)


def pinned_repo(path: Path, revision: str | None, github: str | None) -> tuple[Repo, str]:
    """The repo backend(s) pinned to `revision` (HEAD when unknown or not in the clone).
    GitHub is used only for a pinned revision: its HEAD is the remote default branch,
    not the clone's HEAD."""
    ref = revision or "HEAD"
    local = LocalGitRepo(path, ref=ref)
    try:
        local.describe()
    except ToolError as err:
        if ref == "HEAD":
            raise
        _warn(f"revision {ref} not in the local clone ({err}); using HEAD")
        ref = "HEAD"
        local = LocalGitRepo(path, ref=ref)
        local.describe()
    if not github:
        return local, ref
    if ref == "HEAD":
        _warn("revision unknown: reading the local clone only, not GitHub")
        return local, ref
    owner, _, name = github.partition("/")
    token = os.environ.get("GITHUB_TOKEN", "")
    if not owner or not name or not token:
        raise ValueError("--github needs OWNER/NAME and $GITHUB_TOKEN")
    remote = GitHubRepo(GitHubConfig(owner, name, ref, token))
    return FallbackRepo(remote, local), ref


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rca-agent", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("investigate", help="root-cause one trace")
    inv.add_argument("trace_id")
    inv.add_argument("--repo", type=Path, required=True, help="local clone of the service")
    inv.add_argument("--github", help="OWNER/NAME: read the repo via GitHub first")
    inv.add_argument("--query-url", default=os.environ.get("RCA_QUERY_URL", DEFAULT_QUERY_URL))
    inv.add_argument("--model", help="default: $LLM_MODEL or rca_llm's default")
    inv.add_argument("--max-steps", type=int, default=Budget.max_steps)
    inv.add_argument("--max-tokens", type=int, default=Budget.max_tokens)
    inv.add_argument("--max-output-tokens", type=int, default=Budget.max_output_tokens,
                     help="per call; reasoning models need more")  # fmt: skip
    inv.add_argument("--max-cost", type=float, default=None, help="USD")
    inv.add_argument("--temperature", type=float, default=None)
    inv.add_argument("--out", type=Path, help="write the result JSON here (default stdout)")
    inv.add_argument(
        "--otlp-endpoint",
        default=os.environ.get("RCA_AGENT_OTLP_ENDPOINT") or None,
        help="trace the agent's own run to this collector (e.g. http://127.0.0.1:4318); "
        "default $RCA_AGENT_OTLP_ENDPOINT, else not traced",
    )
    draft = sub.add_parser("draft", help="draft a GitHub issue from an investigation result")
    draft.add_argument("result", type=Path, help="JSON written by investigate --out")
    draft.add_argument("--query-url", default=os.environ.get("RCA_QUERY_URL", DEFAULT_QUERY_URL))
    draft.add_argument("--offline", action="store_true", help="do not check citations")
    draft.add_argument("--out", type=Path, help="default: RESULT with suffix .issue.md")
    draft.add_argument("--force", action="store_true", help="overwrite an existing draft file")
    draft.add_argument(
        "--post", metavar="OWNER/NAME", help="also post it ($GITHUB_SANDBOX_REPO only; asks first)"
    )
    return parser


def build_draft(path: Path, query_url: str, offline: bool) -> IssueDraft:
    result = json.loads(path.read_text(encoding="utf-8"))
    data = stored_report(result)
    if offline:
        return draft_issue(parse_report_schema_only(data), spans=None)
    context = load_trace_context(QueryClient(query_url), str(result.get("trace_id") or ""))
    report = parse_report(data, trace_id=context.trace_id, spans=context.spans)
    return draft_issue(
        report, spans=context.spans, service=context.service,
        revision=context.revision,
    )  # fmt: skip


def approve_at_terminal(draft: IssueDraft, repo: str, visibility: str) -> bool:
    """Show exactly what would be sent; only the typed repo name counts as a yes."""
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        _warn("posting needs a person at a terminal")
        return False
    rule = "=" * 70
    print(f"{rule}\n{draft.title}\n\n{draft.body}{rule}", file=sys.stderr)
    question = f"Post this issue to {repo} ({visibility})? Type the repo name to confirm: "
    print(question, end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip() == repo


def draft_command(args: argparse.Namespace) -> int:
    out = args.out or args.result.with_suffix(".issue.md")
    try:
        draft = build_draft(args.result, args.query_url, args.offline)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w" if args.force else "x", encoding="utf-8", newline="\n") as file:
            file.write(draft.to_markdown())
    except FileExistsError:
        _warn(f"{out} already exists; use --force to overwrite it")
        return 2
    except (ToolError, ReportError, OSError, ValueError, KeyError, TypeError) as err:
        _warn(f"no draft: {err}")
        return 2
    _warn(f"draft written to {out}")
    if not args.post:
        return 0
    try:
        url = post_issue(
            draft, args.post,
            sandbox=os.environ.get("GITHUB_SANDBOX_REPO", ""),
            token=os.environ.get("GITHUB_TOKEN", ""),
            approve=approve_at_terminal,
        )  # fmt: skip
    except PostRefusedError as err:
        _warn(f"not posted: {err}")
        return 1
    print(url)
    return 0


async def investigate(
    args: argparse.Namespace, context: TraceContext, repo: Repo, query: QueryClient
) -> Investigation:
    settings = LLMSettings.from_env()
    model = args.model or settings.model
    budget = Budget(max_steps=args.max_steps, max_tokens=args.max_tokens,
                    max_cost_usd=args.max_cost,
                    max_output_tokens=args.max_output_tokens)  # fmt: skip
    provider = setup_tracing(args.otlp_endpoint) if args.otlp_endpoint else None
    try:
        async with build_client(settings) as client:
            if not client.has_price(model):
                _warn(f"no price for model {model!r}: cost will be missing")
            toolbox = build_toolbox(query, context.trace_id, repo)
            investigator = Investigator(
                client, model, toolbox, context, budget,
                temperature=args.temperature, tracer_provider=provider,
            )  # fmt: skip
            return await investigator.run()
    finally:
        if provider is not None:
            _flush(provider)


def _flush(provider: Any) -> None:
    """Export the agent's spans; a collector that is down only costs a warning."""
    try:
        if not provider.force_flush(timeout_millis=3000):
            _warn("agent trace not exported (collector unreachable?)")
        provider.shutdown()
    except Exception as err:
        _warn(f"agent trace export failed: {type(err).__name__}: {err}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "draft":
        return draft_command(args)
    return investigate_command(args)


def investigate_command(args: argparse.Namespace) -> int:
    try:
        query = QueryClient(args.query_url)
        context = load_trace_context(query, args.trace_id)
        repo, ref = pinned_repo(args.repo, context.revision, args.github)
        if ref != context.revision:  # the prompt must name the code the tools read
            context = dataclasses.replace(context, revision=None)
    except (ToolError, ValueError, KeyError, TypeError) as err:
        _warn(f"setup failed: {err}")
        return 2
    if context.omitted_spans:
        _warn(f"{context.omitted_spans} spans were left out by the query API")
    _warn(f"investigating {context.trace_id} ({context.service}) at {ref}")
    try:
        result = asyncio.run(investigate(args, context, repo, query))
    except Exception as err:
        _warn(f"investigation failed: {type(err).__name__}: {err}")
        return 2
    text = dumps(result)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    _warn(
        f"{result.status} after {result.steps} steps, {len(result.tool_calls)} tool calls, "
        f"${result.cost.cost_usd:.4f}, {result.duration_s:.1f}s"
    )
    return 0 if result.status == "reported" else 1


if __name__ == "__main__":
    sys.exit(main())
