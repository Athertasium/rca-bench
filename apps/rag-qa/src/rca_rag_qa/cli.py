"""Command line:  rag-qa ingest [--corpus DIR]  |  rag-qa ask "QUESTION"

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
    return parser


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
    args: argparse.Namespace, settings_factory: Callable[[], Settings] = Settings.from_env
) -> tuple[int, dict[str, Any]]:
    """Run one command inside a root span; returns (exit code, JSON result)."""
    attrs = {"rag.command": args.command, **code_attributes(run_command)}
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
