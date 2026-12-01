import argparse
import json
from typing import Any

import pytest
from opentelemetry.trace import SpanKind, StatusCode

from rca_rag_qa import cli
from rca_rag_qa.config import ConfigError, Settings

pytestmark = pytest.mark.integration


def _args(*argv: str) -> argparse.Namespace:
    return cli._parser().parse_args(list(argv))


def test_ingest_then_ask(settings: Settings, spans: Any) -> None:
    code, result = cli.run_command(_args("ingest"), lambda: settings)
    assert code == 0 and result["chunks"] == 9 and len(result["trace_id"]) == 32
    code, result = cli.run_command(
        _args("ask", "How long is the warranty on a Lumen robot?"), lambda: settings
    )
    assert code == 0
    assert result["citations"] == ["warranty#0"] and "two-year" in result["answer"]
    root = spans.by_name()["rag-qa ask"][0]
    assert root.parent is None and root.kind is SpanKind.INTERNAL
    assert format(root.context.trace_id, "032x") == result["trace_id"]
    assert spans.by_name()["rag.answer"][0].parent.span_id == root.context.span_id


def test_failure_is_recorded_on_root(spans: Any) -> None:
    def broken() -> Settings:
        raise ConfigError("RAG_DATABASE_URL (or DATABASE_URL) is required")

    code, result = cli.run_command(_args("ask", "q"), broken)
    assert code == 1 and "ConfigError" in result["error"]
    root = spans.by_name()["rag-qa ask"][0]
    assert root.status.status_code is StatusCode.ERROR
    (event,) = root.events
    # the Python SDK stores the flag as the string "True" (collector normalizes it)
    assert event.name == "exception" and event.attributes["exception.escaped"] == "True"


def test_main_prints_json_and_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeTelemetry:
        shut = False

        def shutdown(self) -> None:
            FakeTelemetry.shut = True

    monkeypatch.setattr(cli, "init_telemetry", FakeTelemetry)
    monkeypatch.setattr(
        cli, "run_command", lambda args, scenario=None: (0, {"trace_id": "t", "ok": args.question})
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["ask", "hello"])
    assert exc.value.code == 0 and FakeTelemetry.shut
    assert json.loads(capsys.readouterr().out) == {"trace_id": "t", "ok": "hello"}


def test_parser_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        _args()
