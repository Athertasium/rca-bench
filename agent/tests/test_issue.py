import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from rca_agent import cli, issue
from rca_agent.issue import PostRefusedError, draft_issue, marker, post_issue, stored_report
from rca_agent.markdown import ZWSP, block, code, inline, plain
from rca_agent.report import RcaReport, ReportError, parse_report

TRACE = "c" * 32
ROOT, CHILD = "a" * 16, "b" * 16
SPANS = {ROOT: "rag-qa ask", CHILD: "rag.retrieve"}
SANDBOX = "me/sandbox"
FAKE = "t0ken"
REPORT: dict[str, Any] = {
    "trace_id": TRACE,
    "root_cause": "A commit raised `min_score` to 0.9.",
    "top3": [
        {"category": "misconfiguration", "statement": "threshold too high",
         "culprit": {"span_name": "rag.retrieve", "span_id": CHILD, "file": "cfg.py",
                     "symbol": "MIN_SCORE", "commit": "7d96d22"},
         "span_ids": [CHILD], "confidence": 0.8},
        {"category": "empty_retrieval", "statement": "index empty",
         "culprit": {"config_key": "RAG_TABLE"}, "span_ids": [ROOT], "confidence": 0.1},
    ],
    "evidence": [{"claim": "0 of 3 chunks kept", "span_ids": [CHILD]},
                 {"claim": "answer has no citations", "span_ids": [ROOT, CHILD]}],
    "suggested_fix": "1. Restore 0.2\n2. Add a test",
}  # fmt: skip


def _report(**changes: Any) -> RcaReport:
    return parse_report({**REPORT, **changes}, trace_id=TRACE, spans=SPANS)


def _draft(verified: bool = True, **changes: Any) -> issue.IssueDraft:
    return draft_issue(
        _report(**changes),
        spans=SPANS if verified else None,
        service="rag-qa",
        revision="d" * 40,
    )


def _section(body: str, name: str) -> str:
    return body.split(f"## {name}\n\n")[1].split("\n\n## ")[0]


# --- drafting -----------------------------------------------------------------------


def test_every_claim_cites_its_spans() -> None:
    draft = _draft()
    assert draft.title == "[RCA] rag-qa: A commit raised `min_score` to 0.9."
    assert f"(spans: `{CHILD}`)" in _section(draft.body, "Root cause")
    evidence = _section(draft.body, "Evidence").splitlines()
    assert len(evidence) == 2 and f"(spans: `{ROOT}`, `{CHILD}`)" in evidence[1]
    claims = evidence + _section(draft.body, "Hypotheses considered").splitlines()[::2]
    assert len(claims) == 4
    assert all(re.search(r"\(spans: `[0-9a-f]{16}`", line) for line in claims)
    cited = _section(draft.body, "Cited spans")
    assert f"- `{CHILD}` `rag.retrieve`" in cited and f"- `{ROOT}` `rag-qa ask`" in cited
    assert "file `cfg.py`, symbol `MIN_SCORE`, commit `7d96d22`" in draft.body
    assert "1. Restore 0.2\n2. Add a test" in draft.body
    assert draft.body.rstrip().endswith(marker(TRACE))


def test_unverified_drafts_say_so() -> None:
    assert "Unverified draft" in _draft(verified=False).body
    assert "Unverified draft" not in _draft().body


def test_drafting_checks_the_citations_itself() -> None:
    with pytest.raises(ReportError, match="not spans of trace"):
        draft_issue(_report(), spans={ROOT: "rag-qa ask"})


def test_ordinary_text_stays_copyable() -> None:
    for text in ("C# code", "#!/bin/sh", "step # one"):
        assert ZWSP not in inline(text)
    assert inline("since 7d96d22a it fails") == "since `7d96d22a` it fails"
    assert inline("1000000 defaced items") == "1000000 defaced items"
    assert inline("`7d96d22a`") == "`7d96d22a`"


def test_long_titles_are_cut_at_a_word() -> None:
    title = _draft(root_cause="word " * 60).title
    assert len(title) < 120 and title.endswith("word…")


def test_huge_reports_stay_under_githubs_limit() -> None:
    claims = [{"claim": "*" * 1000, "span_ids": [ROOT]} for _ in range(30)]
    body = _draft(evidence=claims, root_cause="*" * 2000, suggested_fix="*" * 2000).body
    assert len(body) <= issue.MAX_BODY
    assert re.search(r"…\d+ more claims", body) and marker(TRACE) in body


@pytest.mark.parametrize(
    "text",
    ["@octocat", "fixes #12", "GH-12", "org/repo#3", "https://evil.test/x", "www.evil.test"],
)
def test_text_cannot_mention_reference_or_link(text: str) -> None:
    assert text not in inline(text) and inline(text).replace(ZWSP, "") == text


def test_text_cannot_inject_markup() -> None:
    out = inline("![x](http://e.test/p.png) <img src=x> <!-- **b** a|b")
    assert out.startswith("\\!\\[x\\](") and "\\<img src=x\\>" in out
    assert "\\<\\!--" in out and "\\*\\*b\\*\\*" in out and "a\\|b" in out
    assert block("a\n===\n# h\n---") == "a\n\\===\n\\# h\n\\---"
    assert inline("a\n## Evidence") == "a ## Evidence"


def test_inline_code_survives_and_stays_balanced() -> None:
    assert inline("use `a_b` and a_b") == "use `a_b` and a\\_b"
    assert inline("lone ` tick") == "lone \\` tick"
    assert code("a`b @x") == "`a'b @x`" and code("") == "` `"
    assert code("x" * 300, 5) == "`xxxxx…`"


def test_control_characters_and_secrets_are_removed() -> None:
    esc, rlo = chr(27), chr(0x202E)
    assert plain(f"a{esc}[31mb{rlo}c") == "a[31mbc"
    for secret in (
        "sk-ant-api03-abcdefghijklmnop", "ghp_" + "a" * 36, "github_pat_" + "a" * 30,
        "AKIA" + "A" * 16, "Bearer abcdef123456", "postgresql://rca:hunter22@db/x",
        "API_KEY=abcd1234", "password: hunter2hunter2", "password=abc12",
        '{"password": "hunter2hunter2"}', "Authorization: Basic dXNlcjpwYXNz",
        "X-Api-Key: abcdef123456", "AWS_SECRET_ACCESS_KEY=wJalrXUt", "sk_live_" + "a" * 20,
        "xoxb-1234567890-abc",
    ):  # fmt: skip
        assert "[redacted]" in plain(f"saw {secret} here"), secret
    assert "hunter22" not in plain("postgresql://rca:hunter22@db/x")
    for normal in ("max_token=1000000", "basic retrieval", "token: 42."):
        assert plain(normal) == normal
    assert inline("HTTP: 503") == "HTTP: 503"
    assert plain("max_tokens=5 at https://h:80/x") == "max_tokens=5 at https://h:80/x"


# --- stored results -------------------------------------------------------------------


def _result(**changes: Any) -> dict[str, Any]:
    dumped = _report().model_dump(mode="json")
    return {"trace_id": TRACE, "status": "reported", "report": dumped, **changes}


def test_stored_reports_round_trip() -> None:
    assert parse_report(stored_report(_result()), trace_id=TRACE, spans=SPANS) == _report()
    for bad in ([], _result(status="budget_exhausted"), _result(report=None), _result(report={})):
        with pytest.raises(ReportError):
            stored_report(bad)


# --- posting ----------------------------------------------------------------------------


def _github(server: Any, issues: Any = (), post: tuple[int, Any] | None = None) -> None:
    def route(method: str, path: str, query: Any, body: Any) -> tuple[int, Any]:
        if path == f"/repos/{SANDBOX}":
            return 200, {"private": True}
        if path == f"/repos/{SANDBOX}/issues" and method == "GET":
            return 200, issues if isinstance(issues, dict) else list(issues)
        if path == f"/repos/{SANDBOX}/issues":
            return post or (201, {"html_url": "https://github.test/1"})
        return 404, {}

    server.route = route


def _post(server: Any, draft: issue.IssueDraft, approve: Any, repo: str = SANDBOX) -> str:
    return post_issue(draft, repo, sandbox=SANDBOX, token=FAKE, approve=approve, api_url=server.url)


def _posted(server: Any) -> list[Any]:
    return [r[3] for r in server.requests if r[0] == "POST"]


def _yes(*_: Any) -> bool:
    return True


def test_approved_text_is_what_is_sent(http_server: Any) -> None:
    _github(http_server)
    seen: list[Any] = []

    def approve(*args: Any) -> bool:
        seen.append(args)
        assert not _posted(http_server)
        return True

    draft = _draft()
    assert _post(http_server, draft, approve) == "https://github.test/1"
    assert seen == [(draft, SANDBOX, "private")]
    assert _posted(http_server) == [{"title": draft.title, "body": draft.body}]


def test_nothing_is_posted_without_approval(http_server: Any) -> None:
    _github(http_server)
    with pytest.raises(PostRefusedError, match="not approved"):
        _post(http_server, _draft(), lambda *_: False)
    assert not _posted(http_server)


def test_unverified_or_foreign_targets_never_reach_github(http_server: Any) -> None:
    with pytest.raises(PostRefusedError, match="not checked"):
        _post(http_server, _draft(verified=False), _yes)
    for repo in ("other/repo", "me/..", "me", "me/a/b", "me/sandbox?x"):
        with pytest.raises(PostRefusedError):
            _post(http_server, _draft(), _yes, repo)
    for sandbox, token in (("", "t"), (SANDBOX, "")):
        with pytest.raises(PostRefusedError, match="not set"):
            post_issue(
                _draft(), SANDBOX, sandbox=sandbox, token=token, approve=_yes,
                api_url=http_server.url,
            )  # fmt: skip
    assert http_server.requests == []


def test_a_trace_is_not_posted_twice(http_server: Any) -> None:
    existing = {"body": f"x\n\n{marker(TRACE)}\r\n", "html_url": "https://github.test/7"}
    _github(http_server, [{"body": None}, existing, "junk"])
    with pytest.raises(PostRefusedError, match=r"open issue: https://github.test/7"):
        _post(http_server, _draft(), _yes)
    assert not _posted(http_server)


def test_a_quoted_marker_does_not_block_posting(http_server: Any) -> None:
    other = marker("e" * 32)
    _github(http_server, [{"body": f"claim `{marker(TRACE)}`\n\n{other}", "html_url": "u"}])
    assert _post(http_server, _draft(), _yes) == "https://github.test/1"


def test_titles_are_not_live() -> None:
    title = _draft(root_cause="fix org/repo#12, ask @octocat, see https://e.test").title
    assert "#12" not in title and "@octocat" not in title and "https://" not in title
    assert "\\" not in title


def test_github_failures_are_reported(http_server: Any) -> None:
    _github(http_server, {"weird": 1})
    with pytest.raises(PostRefusedError, match="unexpected answer"):
        _post(http_server, _draft(), _yes)
    _github(http_server, post=(502, {}))
    with pytest.raises(PostRefusedError, match="may exist"):
        _post(http_server, _draft(), _yes)
    _github(http_server, post=(422, {}))
    with pytest.raises(PostRefusedError, match="422") as exc:
        _post(http_server, _draft(), _yes)
    assert FAKE not in str(exc.value)
    _github(http_server, post=(201, []))
    assert "no URL" in _post(http_server, _draft(), _yes)


# --- CLI ------------------------------------------------------------------------------


def _serve_trace(server: Any, spans: dict[str, str] = SPANS) -> None:
    rows = [{"span_id": s, "name": n} for s, n in spans.items()]
    routes = {
        f"/api/v1/traces/{TRACE}": {
            "trace": {"trace_id": TRACE, "root_span_id": ROOT, "service_name": "rag-qa"},
            "spans": rows,
        },
        f"/api/v1/traces/{TRACE}/spans/{ROOT}": {
            **rows[0], "resource_attributes": {"vcs.ref.head.revision": "d" * 40}},
    }  # fmt: skip
    server.route = lambda m, path, q, b: (200, routes[path]) if path in routes else (404, {})


@pytest.fixture
def result_file(tmp_path: Path) -> Path:
    path = tmp_path / "result.json"
    path.write_text(json.dumps(_result()), encoding="utf-8")
    return path


def test_draft_writes_local_markdown_only(http_server: Any, result_file: Path) -> None:
    _serve_trace(http_server)
    argv = ["draft", str(result_file), "--query-url", http_server.url]
    assert cli.main(argv) == 0
    out = result_file.with_suffix(".issue.md")
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# \\[RCA\\] rag-qa: ") and "d" * 40 in text
    assert "was checked to exist" in text
    assert not _posted(http_server)
    out.write_text("edited", encoding="utf-8")
    assert cli.main(argv) == 2 and out.read_text(encoding="utf-8") == "edited"
    assert cli.main([*argv, "--force"]) == 0


def test_draft_fails_closed_on_bad_citations(http_server: Any, result_file: Path) -> None:
    _serve_trace(http_server, {ROOT: "rag-qa ask"})
    assert cli.main(["draft", str(result_file), "--query-url", http_server.url]) == 2
    assert not result_file.with_suffix(".issue.md").exists()


def test_draft_rejects_unreadable_results(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    assert cli.main(["draft", str(bad), "--offline"]) == 2
    bad.write_text("{", encoding="utf-8")
    assert cli.main(["draft", str(bad), "--offline"]) == 2


def test_offline_drafts_cannot_be_posted(
    result_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GITHUB_SANDBOX_REPO", SANDBOX)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    assert cli.main(["draft", str(result_file), "--offline", "--post", SANDBOX]) == 1
    assert "not checked" in capsys.readouterr().err


def test_post_flag_posts_and_prints_the_url(
    http_server: Any, result_file: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    _serve_trace(http_server)
    monkeypatch.setattr(cli, "post_issue", lambda *a, **k: "https://github.test/1")
    argv = ["draft", str(result_file), "--query-url", http_server.url, "--post", SANDBOX]
    assert cli.main(argv) == 0
    assert capsys.readouterr().out.strip() == "https://github.test/1"


class _Stdin:
    def __init__(self, answer: str, tty: bool) -> None:
        self.answer, self.tty = answer, tty

    def isatty(self) -> bool:
        return self.tty

    def readline(self) -> str:
        return self.answer


@pytest.mark.parametrize(
    ("answer", "tty", "expected"),
    [
        (SANDBOX + "\n", True, True),
        ("y\n", True, False),
        ("", True, False),
        (SANDBOX + "\n", False, False),
    ],
)
def test_only_the_typed_repo_name_at_a_terminal_approves(
    answer: str, tty: bool, expected: bool, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    monkeypatch.setattr(sys, "stdin", _Stdin(answer, tty))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    draft = _draft()
    assert cli.approve_at_terminal(draft, SANDBOX, "PUBLIC") is expected
    assert (draft.body in capsys.readouterr().err) is tty
