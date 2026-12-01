import argparse
import json
import logging
import subprocess
from collections.abc import Callable
from typing import Any

import pytest
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.trace import SpanKind, StatusCode

from rca_tool_agent import cli, telemetry
from rca_tool_agent.config import ConfigError, Settings


def _args(*argv: str) -> argparse.Namespace:
    return cli._parser().parse_args(list(argv))


def test_ask_without_database(make_settings: Callable[..., Settings], spans: Any) -> None:
    code, result = cli.run_command(_args("ask", "What is 17.5% of 240?"), make_settings)
    assert code == 0 and result["answer"] == "17.5% of 240 is 42."
    assert result["tool_calls"] == ["calculator"] and len(result["trace_id"]) == 32
    root = spans.by_name()["tool-agent ask"][0]
    assert root.parent is None and root.kind is SpanKind.INTERNAL
    assert format(root.context.trace_id, "032x") == result["trace_id"]
    agent = spans.by_name()["invoke_agent tool-agent"][0]
    assert agent.parent is not None and agent.parent.span_id == root.context.span_id


@pytest.mark.integration
def test_seed_then_ask(settings: Settings, pg_dsn: str) -> None:
    code, result = cli.run_command(_args("seed"), lambda: settings)
    assert code == 0 and result["customers"] == 3 and result["orders"] == 3
    code, result = cli.run_command(_args("ask", "Who placed order A-1003?"), lambda: settings)
    assert code == 0 and "Jun Park" in result["answer"]


def test_failure_is_recorded_on_root(spans: Any) -> None:
    def broken() -> Settings:
        raise ConfigError("TOOL_AGENT_MAX_STEPS must be >= 1")

    code, result = cli.run_command(_args("ask", "q"), broken)
    assert code == 1 and "ConfigError" in result["error"]
    root = spans.by_name()["tool-agent ask"][0]
    assert root.status.status_code is StatusCode.ERROR
    (event,) = root.events
    assert event.name == "exception" and event.attributes["exception.escaped"] == "True"


def test_seed_without_database_fails(make_settings: Callable[..., Settings]) -> None:
    code, result = cli.run_command(_args("seed"), make_settings)
    assert code == 1 and "TOOL_AGENT_DATABASE_URL" in result["error"]


def test_main_prints_json_and_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeTelemetry:
        shut = False

        def shutdown(self) -> None:
            FakeTelemetry.shut = True

    monkeypatch.setattr(cli, "init_telemetry", FakeTelemetry)
    monkeypatch.setattr(
        cli, "run_command", lambda args, scenario=None: (1, {"trace_id": "t", "q": args.question})
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["ask", "hello"])
    assert exc.value.code == 1 and FakeTelemetry.shut
    assert json.loads(capsys.readouterr().out) == {"trace_id": "t", "q": "hello"}


def test_parser_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        _args()


# --- telemetry -------------------------------------------------------------------------


def test_resource_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOOL_AGENT_SERVICE_VERSION", "1.2.3-bad")
    monkeypatch.setenv("DEPLOYMENT_ID", "deploy-7")
    monkeypatch.setenv("RCA_GIT_SHA", "abc123")
    attrs = telemetry.build_resource().attributes
    assert attrs["service.name"] == "tool-agent" and attrs["service.version"] == "1.2.3-bad"
    assert attrs["deployment.id"] == "deploy-7" and attrs["vcs.ref.head.revision"] == "abc123"


def test_resource_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("TOOL_AGENT_SERVICE_VERSION", "DEPLOYMENT_ID", "RCA_GIT_SHA"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(telemetry, "git_revision", lambda: None)
    attrs = telemetry.build_resource().attributes
    assert attrs["service.version"] == "1.0.0"
    assert "deployment.id" not in attrs and "vcs.ref.head.revision" not in attrs


def test_git_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RCA_GIT_SHA", raising=False)
    sha = telemetry.git_revision()
    assert sha is not None and len(sha) == 40

    def missing(*_: object, **__: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert telemetry.git_revision() is None


def test_init_telemetry_wires_exporters_and_logging() -> None:
    app_log = logging.getLogger("rca_tool_agent")
    before = list(app_log.handlers)
    tel = telemetry.init_telemetry("http://127.0.0.1:9/")
    try:
        added = [h for h in app_log.handlers if h not in before]
        assert len(added) == 1 and isinstance(added[0], LoggingHandler)
        assert tel.tracer_provider.resource.attributes["service.name"] == "tool-agent"
    finally:
        for handler in app_log.handlers[len(before) :]:
            app_log.removeHandler(handler)
        tel.shutdown()
