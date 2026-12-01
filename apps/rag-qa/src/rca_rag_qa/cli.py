"""Command line:  rag-qa ingest [--corpus DIR]  |  ask "QUESTION"  |  run --scenario ID

`run --scenario ID` runs a named input from apps/rag-qa/scenarios.json (`run --list`
lists them) and adds `scenario`, `expectation_met` and `expectation_failures` to
the JSON. Exit code 2 for an unknown scenario.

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
from pathlib import Path
from typing import Any

from opentelemetry.trace import SpanKind, Status, StatusCode

from rca_rag_qa.config import Settings
from rca_rag_qa.llm import LLMClient
from rca_rag_qa.pipeline import RagPipeline
from rca_rag_qa.scenarios import Scenario, ScenarioError, check_expectations, load_scenarios
from rca_rag_qa.store import VectorStore, connect
from rca_rag_qa.telemetry import code_attributes, init_telemetry, tracer

log = logging.getLogger("rca_rag_qa.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-qa", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="chunk, embed and store the corpus")
    ingest.add_argument("--corpus", type=Path, default=None, help="directory of *.md files")
    ask = sub.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    run = sub.add_parser("run", help="run a named scenario from scenarios.json")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--scenario", metavar="ID", help="scenario id")
    which.add_argument("--list", action="store_true", help="list scenarios as JSON")
    return parser


def scenario_args(scenario: Scenario) -> argparse.Namespace:
    """The plain command a scenario stands for (ingest uses the configured corpus)."""
    extra: dict[str, Any] = {"corpus": None} if scenario.command == "ingest" else {}
    return argparse.Namespace(command=scenario.command, **extra, **scenario.args)


def with_expectations(scenario: Scenario, code: int, result: dict[str, Any]) -> dict[str, Any]:
    failures = ["command failed"] if code != 0 else check_expectations(scenario.expect, result)
    return {
        **result,
        "scenario": scenario.id,
        "expectation_met": not failures,
        "expectation_failures": failures,
    }


def _run(settings: Settings, args: argparse.Namespace) -> dict[str, Any]:
    llm = LLMClient(settings)
    try:
        with connect(settings.database_url) as conn:
            pipeline = RagPipeline(settings, llm, VectorStore(conn, settings.embed_dim))
            if args.command == "ingest":
                return asdict(pipeline.ingest(args.corpus))
            answer = pipeline.answer(args.question)
            return {
                "answer": answer.text,
                "citations": list(answer.citations),
                "invalid_citations": list(answer.invalid_citations),
                "context": [c.chunk_id for c in answer.context],
            }
    finally:
        llm.close()


def run_command(
    args: argparse.Namespace,
    settings_factory: Callable[[], Settings] = Settings.from_env,
    scenario: Scenario | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run one command inside a root span; returns (exit code, JSON result)."""
    attrs: dict[str, Any] = {"rag.command": args.command, **code_attributes(run_command)}
    if scenario is not None:
        attrs["rag.scenario"] = scenario.id
    with tracer.start_as_current_span(
        f"rag-qa {args.command}",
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
            log.exception("rag-qa %s failed", args.command)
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
        print(f"rag-qa: {err}", file=sys.stderr)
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
