import logging
import subprocess

import pytest
from opentelemetry.instrumentation.logging.handler import LoggingHandler

from rca_rag_qa import telemetry


def test_resource_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_SERVICE_VERSION", "1.2.3-bad")
    monkeypatch.setenv("DEPLOYMENT_ID", "deploy-42")
    monkeypatch.setenv("DEPLOYMENT_ENVIRONMENT", "bench")
    monkeypatch.setenv("RCA_GIT_SHA", "abc123")
    attrs = telemetry.build_resource().attributes
    assert attrs["service.name"] == "rag-qa"
    assert attrs["service.version"] == "1.2.3-bad"
    assert attrs["deployment.id"] == "deploy-42"
    assert attrs["deployment.environment.name"] == "bench"
    assert attrs["vcs.ref.head.revision"] == "abc123"


def test_resource_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("RAG_SERVICE_VERSION", "DEPLOYMENT_ID", "RCA_GIT_SHA"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(telemetry, "git_revision", lambda: None)
    attrs = telemetry.build_resource().attributes
    assert attrs["service.version"] == "1.0.0"
    assert "deployment.id" not in attrs and "vcs.ref.head.revision" not in attrs


def test_git_revision_from_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RCA_GIT_SHA", raising=False)
    sha = telemetry.git_revision()
    assert sha is not None and len(sha) == 40


def test_git_revision_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RCA_GIT_SHA", raising=False)

    def missing(*_: object, **__: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert telemetry.git_revision() is None


def test_init_telemetry_wires_exporters_and_logging() -> None:
    app_log = logging.getLogger("rca_rag_qa")
    before = list(app_log.handlers)
    tel = telemetry.init_telemetry("http://127.0.0.1:9/")
    try:
        added = [h for h in app_log.handlers if h not in before]
        assert len(added) == 1 and isinstance(added[0], LoggingHandler)
        assert tel.tracer_provider.resource.attributes["service.name"] == "rag-qa"
    finally:
        for handler in app_log.handlers[len(before) :]:
            app_log.removeHandler(handler)
        tel.shutdown()
