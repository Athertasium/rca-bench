import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from rca_agent import cli
from rca_agent.context import load_trace_context
from rca_agent.tools import ToolError
from rca_agent.tools.repo import FallbackRepo, LocalGitRepo
from rca_agent.tools.traces import QueryClient
from rca_llm import FakeProvider, LLMClient, PriceTable, ProviderResponse, ToolUseBlock, Usage

TRACE = "c" * 32
ROOT, CHILD = "a" * 16, "b" * 16


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "A", "GIT_AUTHOR_EMAIL": "a@example.test",
            "GIT_COMMITTER_NAME": "A", "GIT_COMMITTER_EMAIL": "a@example.test"}  # fmt: skip
    return subprocess.run(  # noqa: S603 - test helper, fixed argv
        ["git", *args],  # noqa: S607 - git from PATH
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def clone(tmp_path: Path) -> tuple[Path, str]:
    """A clone whose HEAD moved past the deployed revision; returns (path, deployed sha)."""
    root = tmp_path / "clone"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "cfg.py").write_bytes(b"MIN_SCORE = 0.9\n")
    _git(root, "add", "cfg.py")
    _git(root, "commit", "-qm", "deployed")
    deployed = _git(root, "rev-parse", "HEAD")
    (root / "cfg.py").write_bytes(b"MIN_SCORE = 0.2\n")
    _git(root, "commit", "-qam", "later fix")
    return root, deployed


def _routes(revision: str | None) -> dict[str, Any]:
    resource = {"service.name": "rag-qa"} | (
        {"vcs.ref.head.revision": revision} if revision else {}
    )
    span = {"span_id": ROOT, "name": "rag-qa ask", "status_code": "unset", "depth": 0}
    child = {"span_id": CHILD, "name": "rag.retrieve", "parent_span_id": ROOT,
             "status_code": "unset", "depth": 1}  # fmt: skip
    trace = {"trace_id": TRACE, "root_span_id": ROOT, "root_span_name": "rag-qa ask",
             "service_name": "rag-qa", "start_ns": 10**18,
             "span_count": 2, "error_count": 0}  # fmt: skip
    return {
        f"/api/v1/traces/{TRACE}": {"trace": trace, "spans": [span, child], "omitted_spans": 0},
        f"/api/v1/traces/{TRACE}/spans/{ROOT}": {**span, "resource_attributes": resource},
    }


def _serve(http_server: Any, routes: dict[str, Any]) -> str:
    http_server.route = lambda method, path, query, body: (
        (200, routes[path]) if path in routes else (404, {"detail": "not found"})
    )
    return str(http_server.url)


def test_context_has_spans_and_the_deployed_revision(http_server: Any) -> None:
    url = _serve(http_server, _routes("D" * 40))
    ctx = load_trace_context(QueryClient(url), TRACE.upper())
    assert ctx.trace_id == TRACE and ctx.revision == "d" * 40 and ctx.service == "rag-qa"
    assert ctx.spans == {ROOT: "rag-qa ask", CHILD: "rag.retrieve"}
    _serve(http_server, _routes("not-a-sha"))
    assert load_trace_context(QueryClient(url), TRACE).revision is None
    with pytest.raises(ValueError, match="32 hex"):
        load_trace_context(QueryClient(url), "xyz")
    with pytest.raises(ToolError, match="not found"):
        load_trace_context(QueryClient(url), "e" * 32)


def test_repo_is_pinned_to_the_deployed_revision(clone: tuple[Path, str]) -> None:
    path, deployed = clone
    repo, ref = cli.pinned_repo(path, deployed, None)
    assert ref == deployed and repo.read("cfg.py") == "MIN_SCORE = 0.9\n"
    repo, ref = cli.pinned_repo(path, "f" * 40, None)  # not in the clone
    assert ref == "HEAD" and repo.read("cfg.py") == "MIN_SCORE = 0.2\n"
    repo, ref = cli.pinned_repo(path, None, None)
    assert ref == "HEAD" and isinstance(repo, LocalGitRepo)


def test_unpinned_github_is_not_used(
    clone: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = clone
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    repo, ref = cli.pinned_repo(path, "f" * 40, "lumen/services")  # not in the clone
    assert ref == "HEAD" and isinstance(repo, LocalGitRepo)


def test_github_is_pinned_too(clone: tuple[Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    path, deployed = clone
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    repo, _ = cli.pinned_repo(path, deployed, "lumen/services")
    assert isinstance(repo, FallbackRepo)
    assert repo.primary.config.ref == deployed  # type: ignore[attr-defined]
    monkeypatch.delenv("GITHUB_TOKEN")
    with pytest.raises(ValueError, match="GITHUB_TOKEN"):
        cli.pinned_repo(path, deployed, "lumen/services")


def _scripted_client(*responses: ProviderResponse) -> Any:
    def build(_settings: Any) -> LLMClient:
        return LLMClient(FakeProvider(list(responses)), PriceTable.default())

    return build


REPORT = {
    "root_cause": "min_score 0.9 filters out every chunk",
    "top3": [{"category": "misconfiguration", "statement": "threshold too high",
              "culprit": {"span_name": "rag.retrieve", "file": "cfg.py", "symbol": "MIN_SCORE"},
              "span_ids": [CHILD], "confidence": 0.7}],
    "evidence": [{"claim": "no chunks retrieved", "span_ids": [CHILD]}],
    "suggested_fix": "lower MIN_SCORE",
}  # fmt: skip


def test_investigate_end_to_end(
    http_server: Any, clone: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, deployed = clone
    url = _serve(http_server, _routes(deployed))
    fetch = ToolUseBlock("t1", "fetch_source", {"path": "cfg.py"})
    submit = ToolUseBlock("r1", "submit_report", REPORT)
    usage = Usage(input_tokens=500, output_tokens=100)
    monkeypatch.setattr(cli, "build_client", _scripted_client(
        ProviderResponse("claude-haiku-5-5", (fetch,), "tool_use", usage),
        ProviderResponse("claude-haiku-5-5", (submit,), "tool_use", usage),
    ))  # fmt: skip
    monkeypatch.setenv("LLM_MODEL", "claude-haiku-5-5")
    out = tmp_path / "out" / "result.json"
    code = cli.main(["investigate", TRACE, "--repo", str(path), "--query-url", url,
                     "--out", str(out)])  # fmt: skip
    assert code == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "reported" and result["report"]["trace_id"] == TRACE
    fetched = next(c for c in result["tool_calls"] if c["name"] == "fetch_source")
    assert not fetched["is_error"] and result["cost"]["cost_usd"] > 0


def test_investigate_without_a_report_exits_1(
    http_server: Any, clone: tuple[Path, str], capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    path, deployed = clone
    url = _serve(http_server, _routes(deployed))
    talk = ProviderResponse("claude-haiku-5-5", (), "end_turn", Usage(10, 10))
    monkeypatch.setattr(cli, "build_client", _scripted_client(talk, talk, talk))
    code = cli.main(["investigate", TRACE, "--repo", str(path), "--query-url", url,
                     "--max-steps", "3", "--model", "claude-haiku-5-5"])  # fmt: skip
    assert code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "budget_exhausted"


def test_setup_errors_exit_2(http_server: Any, tmp_path: Path) -> None:
    url = _serve(http_server, {})
    assert cli.main(["investigate", TRACE, "--repo", str(tmp_path), "--query-url", url]) == 2
    assert cli.main(["investigate", TRACE, "--repo", str(tmp_path), "--query-url", "ftp://x"]) == 2
