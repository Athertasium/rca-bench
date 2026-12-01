"""`rca-agent investigate TRACE_ID --repo PATH`: investigate one trace, print the result.

The result (JSON: status, report, steps, tool calls, cost, duration) goes to --out or
stdout; progress and warnings to stderr. Exit 0 = reported, 1 = no valid report,
2 = setup error (bad arguments, trace unreadable, missing credentials).

LLM: LLM_PROVIDER / LLM_MODEL / LLM_TIMEOUT_S / LLM_MAX_ATTEMPTS (rca_llm), key from
ANTHROPIC_API_KEY. Query API: --query-url or $RCA_QUERY_URL. GitHub (optional,
--github OWNER/NAME): token from $GITHUB_TOKEN; the local clone stays the fallback.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import os
import sys
from pathlib import Path
from typing import Any

from rca_agent.context import TraceContext, load_trace_context
from rca_agent.loop import Budget, Investigation, Investigator, dumps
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
    inv.add_argument("--max-cost", type=float, default=None, help="USD")
    inv.add_argument("--temperature", type=float, default=None)
    inv.add_argument("--out", type=Path, help="write the result JSON here (default stdout)")
    inv.add_argument(
        "--otlp-endpoint",
        default=os.environ.get("RCA_AGENT_OTLP_ENDPOINT") or None,
        help="trace the agent's own run to this collector (e.g. http://127.0.0.1:4318); "
        "default $RCA_AGENT_OTLP_ENDPOINT, else not traced",
    )
    return parser


async def investigate(
    args: argparse.Namespace, context: TraceContext, repo: Repo, query: QueryClient
) -> Investigation:
    settings = LLMSettings.from_env()
    model = args.model or settings.model
    budget = Budget(max_steps=args.max_steps, max_tokens=args.max_tokens,
                    max_cost_usd=args.max_cost)  # fmt: skip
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
