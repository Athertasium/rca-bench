import base64
from pathlib import Path
from typing import Any

import pytest

from rca_agent.tools import GitHubConfig, ToolError, make_repo
from rca_agent.tools.github import GitHubRepo
from rca_agent.tools.repo import FallbackRepo, LocalGitRepo, RepoUnavailable

SHA = "7d96d22262aa76344a8a8a3877f9730f78d836eb"
SOURCE = "a = 1\nMIN_SCORE = 0.9\nb = 2\n"
COMMIT = {
    "sha": SHA,
    "commit": {"author": {"name": "Dana", "date": "2026-11-24T20:22:00Z"},
               "message": "tune: tighten threshold\n\nbody"},
    "files": [{"filename": "apps/rag/config.py", "status": "modified",
               "patch": "@@ -1 +1 @@\n-MIN_SCORE = 0.2\n+MIN_SCORE = 0.9"}],
}  # fmt: skip


def _range(start: int, end: int, oid: str, headline: str, who: str) -> dict[str, Any]:
    commit = {"oid": oid, "messageHeadline": headline, "author": {"name": who, "date": "d"}}
    return {"startingLine": start, "endingLine": end, "commit": commit}


RANGES = [_range(1, 1, "a" * 40, "init", "Ann"), _range(2, 3, SHA, "tune", "Dana")]
BLAME = {"data": {"repository": {"object": {"blame": {"ranges": RANGES}}}}}


def _route(method: str, path: str, query: dict[str, list[str]], body: Any) -> tuple[int, Any]:
    repo = "/repos/lumen/services"
    if path == f"{repo}/contents/apps/rag/config.py":
        assert query["ref"] == ["fault-ref"]
        content = base64.b64encode(SOURCE.encode()).decode()
        return 200, {"type": "file", "encoding": "base64", "content": content}
    if path == f"{repo}/contents/apps":
        return 200, [{"type": "dir"}]
    if path == f"{repo}/commits" and method == "GET":
        assert query["sha"] == ["fault-ref"]
        return 200, [COMMIT]
    if path in (f"{repo}/commits/{SHA}", f"{repo}/commits/fault-ref"):
        return 200, COMMIT
    if path == "/graphql":
        assert body["variables"]["path"] == "apps/rag/config.py"
        return 200, BLAME
    if path == f"{repo}/commits/{'0' * 8}":
        return 422, {"message": "No commit found"}
    return 404, {"message": "Not Found"}


def _repo(url: str, token: str = "t0ken") -> GitHubRepo:  # noqa: S107 - fake token
    return GitHubRepo(GitHubConfig("lumen", "services", "fault-ref", token, api_url=url))


def test_github_backend(http_server: Any) -> None:
    http_server.route = _route
    repo = _repo(http_server.url)
    assert repo.describe() == {"backend": "github", "repository": "lumen/services", "head": SHA}
    assert repo.read("apps/rag/config.py") == SOURCE
    blame = repo.blame("apps/rag/config.py", 2, 9)
    assert [(b["line"], b["author"], b["text"]) for b in blame] == [
        (2, "Dana", "MIN_SCORE = 0.9"),
        (3, "Dana", "b = 2"),
    ]
    log = repo.log("apps/rag/config.py", 5)
    assert log == [
        {
            "sha": SHA,
            "author": "Dana",
            "date": "2026-11-24T20:22:00Z",
            "subject": "tune: tighten threshold",
            "files": ["apps/rag/config.py"],
            "files_total": 1,
        }
    ]
    shown = repo.show(SHA)
    assert shown["files"] == [{"status": "modified", "path": "apps/rag/config.py"}]
    assert "+MIN_SCORE = 0.9" in shown["diff"] and shown["message"].endswith("body")
    headers = http_server.requests[0][4]
    assert headers["Authorization"] == "Bearer t0ken" and headers["User-Agent"] == "rca-agent"


def test_github_errors(http_server: Any) -> None:
    http_server.route = _route
    repo = _repo(http_server.url)
    with pytest.raises(ToolError, match="not found on GitHub"):
        repo.read("missing.py")
    with pytest.raises(ToolError, match="is not a file"):
        repo.read("apps")
    with pytest.raises(ToolError, match="answered 422"):
        repo.show("0" * 8)
    http_server.route = lambda *a: (403, {"message": "rate limited"})
    with pytest.raises(RepoUnavailable, match="403"):
        repo.read("apps/rag/config.py")
    http_server.route = lambda *a: (200, {"data": {"repository": {"object": None}}})
    with pytest.raises(ToolError, match="no blame"):
        repo.blame("x.py", 1, 2)
    with pytest.raises(RepoUnavailable, match="unreachable"):
        _repo("http://127.0.0.1:9").read("x.py")


def test_make_repo_falls_back_to_the_local_clone(http_server: Any, tmp_path: Path) -> None:
    http_server.route = lambda *a: (503, {"message": "down"})
    config = GitHubConfig("lumen", "services", "main", "t", api_url=http_server.url)
    fallback = make_repo(tmp_path, config)
    assert isinstance(fallback, FallbackRepo)
    with pytest.raises(ToolError, match="not a git repository"):  # local answered, not GitHub
        fallback.describe()
    assert isinstance(make_repo(github=config), GitHubRepo)
    assert isinstance(make_repo(tmp_path), LocalGitRepo)
    with pytest.raises(ValueError, match="configure"):
        make_repo()


def test_github_never_leaks_or_forwards_the_token(http_server: Any) -> None:
    config = GitHubConfig("lumen", "services", "main", "s3cret-token", api_url=http_server.url)
    assert "s3cret-token" not in repr(config)
    with pytest.raises(ValueError, match="https"):
        GitHubConfig("o", "r", "main", "t", api_url="http://api.example.com")
    http_server.route = lambda *a: (302, {"Location": "http://evil.example/steal"})
    with pytest.raises(RepoUnavailable, match="302"):  # not followed
        _repo(http_server.url).read("x.py")
    assert len(http_server.requests) == 1


def test_github_graphql_errors_and_large_files(http_server: Any) -> None:
    http_server.route = lambda *a: (200, {"errors": [{"type": "RATE_LIMITED"}]})
    with pytest.raises(RepoUnavailable, match="GraphQL error"):
        _repo(http_server.url).blame("x.py", 1, 2)
    http_server.route = lambda *a: (200, {"type": "file", "encoding": "none", "content": ""})
    with pytest.raises(ToolError, match="too large"):
        _repo(http_server.url).read("big.bin")


def test_github_log_fetches_files_for_the_newest_commits_only(http_server: Any) -> None:
    commits = [{**COMMIT, "sha": f"{i:040x}"} for i in range(1, 8)]

    def route(method: str, path: str, query: dict[str, list[str]], body: Any) -> tuple[int, Any]:
        if path.endswith("/commits"):
            return 200, commits
        return 200, COMMIT

    http_server.route = route
    log = _repo(http_server.url).log(None, 7)
    assert len(log) == 7 and len(http_server.requests) == 1 + 5
    assert "files" in log[4] and "files" not in log[5]


def test_a_github_404_falls_back_to_the_local_clone(http_server: Any, tmp_path: Path) -> None:
    import subprocess

    local = tmp_path / "clone"
    local.mkdir()
    for args in (["init", "-q", "-b", "main"], ["config", "user.email", "a@b.c"],
                 ["config", "user.name", "A"]):  # fmt: skip
        subprocess.run(["git", *args], cwd=local, check=True)  # noqa: S603, S607
    (local / "f.py").write_bytes(b"only here\n")
    subprocess.run(["git", "add", "f.py"], cwd=local, check=True)  # noqa: S607
    subprocess.run(["git", "commit", "-qm", "local only"], cwd=local, check=True)  # noqa: S607
    http_server.route = lambda *a: (404, {"message": "Not Found"})
    repo = make_repo(local, GitHubConfig("o", "r", "main", "t", api_url=http_server.url))
    assert repo.read("f.py") == "only here\n"
