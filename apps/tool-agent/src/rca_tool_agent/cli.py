"""Command line:  tool-agent seed  |  tool-agent ask "QUESTION"

Each command is one trace; its id is printed (JSON on stdout) so the fault
injector and the RCA agent can find it. Exit code 1 if the command failed (the
trace is still flushed).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from opentelemetry.trace import SpanKind, Status, StatusCode

from rca_tool_agent.agent import Agent
from rca_tool_agent.config import Settings
from rca_tool_agent.db import LazyStore, OrderStore, connect
from rca_tool_agent.llm import ChatClient
from rca_tool_agent.telemetry import code_attributes, init_telemetry, tracer
from rca_tool_agent.tools import Toolbox

log = logging.getLogger("rca_tool_agent.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tool-agent", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed", help="create the tool_agent schema and upsert the demo rows")
    ask = sub.add_parser("ask", help="answer a question using the tools")
    ask.add_argument("question")
    return parser


def _run(settings: Settings, args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "seed":
        with connect(settings.database_url) as conn:
            customers, orders = OrderStore(conn).seed()
        return {"customers": customers, "orders": orders}
    with LazyStore(settings.database_url) as store:
        toolbox = Toolbox(settings, store)
        chat = ChatClient(settings, list(toolbox.tools.values()))
        result = Agent(settings, chat, toolbox).run(args.question)
    out = asdict(result)
    out["tool_calls"] = list(result.tool_calls)
    return out


def run_command(
    args: argparse.Namespace, settings_factory: Callable[[], Settings] = Settings.from_env
) -> tuple[int, dict[str, Any]]:
    """Run one command inside a root span; returns (exit code, JSON result)."""
    attrs = {"tool_agent.command": args.command, **code_attributes(run_command)}
    with tracer.start_as_current_span(
        f"tool-agent {args.command}",
        kind=SpanKind.INTERNAL,  # a CLI run: no inbound request
        attributes=attrs,
        set_status_on_exception=False,
        record_exception=False,
    ) as root:
        trace_id = format(root.get_span_context().trace_id, "032x")
        try:
            result = _run(settings_factory(), args)
        except Exception as err:
            root.record_exception(err, escaped=True)
            root.set_status(Status(StatusCode.ERROR, f"{type(err).__name__}: {err}"[:500]))
            log.exception("tool-agent %s failed", args.command)
            return 1, {"trace_id": trace_id, "error": f"{type(err).__name__}: {err}"}
        return 0, {"trace_id": trace_id, **result}


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    telemetry = init_telemetry()
    try:
        code, result = run_command(args)
    finally:
        telemetry.shutdown()
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(code)


if __name__ == "__main__":
    main()
