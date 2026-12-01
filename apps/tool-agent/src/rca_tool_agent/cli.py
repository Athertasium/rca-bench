"""Command line:  tool-agent seed  |  ask "QUESTION"  |  run --scenario ID

`run --scenario ID` runs a named input from apps/tool-agent/scenarios.json (`run
--list` lists them) and adds `scenario`, `expectation_met` and
`expectation_failures` to the JSON. Exit code 2 for an unknown scenario.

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
from rca_tool_agent.scenarios import Scenario, ScenarioError, check_expectations, load_scenarios
from rca_tool_agent.telemetry import code_attributes, init_telemetry, tracer
from rca_tool_agent.tools import Toolbox

log = logging.getLogger("rca_tool_agent.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tool-agent", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed", help="create the tool_agent schema and upsert the demo rows")
    ask = sub.add_parser("ask", help="answer a question using the tools")
    ask.add_argument("question")
    run = sub.add_parser("run", help="run a named scenario from scenarios.json")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--scenario", metavar="ID", help="scenario id")
    which.add_argument("--list", action="store_true", help="list scenarios as JSON")
    return parser


def scenario_args(scenario: Scenario) -> argparse.Namespace:
    """The plain command a scenario stands for."""
    return argparse.Namespace(command=scenario.command, **scenario.args)


def with_expectations(scenario: Scenario, code: int, result: dict[str, Any]) -> dict[str, Any]:
    failures = ["command failed"] if code != 0 else check_expectations(scenario.expect, result)
    return {
        **result,
        "scenario": scenario.id,
        "expectation_met": not failures,
        "expectation_failures": failures,
    }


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
    args: argparse.Namespace,
    settings_factory: Callable[[], Settings] = Settings.from_env,
    scenario: Scenario | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run one command inside a root span; returns (exit code, JSON result)."""
    attrs: dict[str, Any] = {"tool_agent.command": args.command, **code_attributes(run_command)}
    if scenario is not None:
        attrs["tool_agent.scenario"] = scenario.id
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


def _resolve_run(args: argparse.Namespace) -> Scenario | None:
    """For `run`: the scenario (None after printing --list); exits 2 on a bad id/file."""
    try:
        scenarios = load_scenarios()
        if args.list:
            listing = [
                {"id": s.id, "command": s.command, "description": s.description}
                for s in scenarios.values()
            ]
            print(json.dumps(listing, ensure_ascii=False, indent=2))
            return None
        if args.scenario not in scenarios:
            known = ", ".join(scenarios) or "none"
            raise ScenarioError(f"unknown scenario {args.scenario!r} (known: {known})")
    except ScenarioError as err:
        print(f"tool-agent: {err}", file=sys.stderr)
        sys.exit(2)
    return scenarios[args.scenario]


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    scenario: Scenario | None = None
    if args.command == "run":
        scenario = _resolve_run(args)
        if scenario is None:
            sys.exit(0)
        args = scenario_args(scenario)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    telemetry = init_telemetry()
    try:
        code, result = run_command(args, scenario=scenario)
    finally:
        telemetry.shutdown()
    if scenario is not None:
        result = with_expectations(scenario, code, result)
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(code)


if __name__ == "__main__":
    main()
