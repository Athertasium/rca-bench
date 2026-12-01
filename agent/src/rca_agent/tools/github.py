"""GitHub backend for the repo tools (REST for contents/commits, GraphQL for blame).

Errors raise ToolError (RepoUnavailable when GitHub cannot be used at all: network,
401/403/429, 5xx, GraphQL errors); FallbackRepo then asks the local clone - including
for a 404, since fault commits may exist only locally. The token is never part of an
output, an error or the config's repr, and redirects are not followed (urllib would
forward the Authorization header to another host).
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from rca_agent.tools.base import ToolError, clip
from rca_agent.tools.repo import (
    MAX_DIFF_CHARS,
    MAX_FILES,
    MAX_LINE_CHARS,
    MAX_MESSAGE_CHARS,
    MAX_PATH_CHARS,
    MAX_SUBJECT_CHARS,
    RepoUnavailable,
    lines_of,
)

API_URL = "https://api.github.com"
FILES_FOR_COMMITS = 5  # recent_commits lists changed files for the newest N only
_BLAME_QUERY = """
query($owner: String!, $name: String!, $ref: String!, $path: String!) {
  repository(owner: $owner, name: $name) {
    object(expression: $ref) {
      ... on Commit {
        blame(path: $path) {
          ranges {
            startingLine endingLine
            commit { oid messageHeadline author { name date } }
          }
        }
      }
    }
  }
}
"""


@dataclass(frozen=True)
class GitHubConfig:
    owner: str
    name: str
    ref: str  # branch, tag or SHA the investigation is about
    token: str = field(repr=False)
    api_url: str = API_URL
    timeout_s: float = 15.0

    def __post_init__(self) -> None:
        url = urllib.parse.urlsplit(self.api_url)
        local = url.hostname in ("127.0.0.1", "localhost")
        if url.scheme != "https" and not (url.scheme == "http" and local):
            raise ValueError("GitHub API URL must be https (http only for localhost tests)")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # the 3xx surfaces as an HTTPError instead of being followed


class GitHubRepo:
    def __init__(self, config: GitHubConfig) -> None:
        self.config = config
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _request(
        self, path: str, body: Any = None, accept: str = "application/vnd.github+json"
    ) -> Any:
        url = f"{self.config.api_url.rstrip('/')}{path}"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(  # noqa: S310 - https API URL from config
            url,
            data=data,
            method="POST" if body is not None else "GET",
            headers={
                "Accept": accept,
                "Authorization": f"Bearer {self.config.token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "rca-agent",
            },
        )
        try:
            with self._opener.open(req, timeout=self.config.timeout_s) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as err:
            if err.code == 404:
                raise ToolError(f"not found on GitHub: {path.split('?')[0]}") from err
            if err.code in (401, 403, 429) or err.code >= 500 or 300 <= err.code < 400:
                raise RepoUnavailable(f"GitHub answered {err.code}") from err
            raise ToolError(f"GitHub answered {err.code} for {path.split('?')[0]}") from err
        except (OSError, urllib.error.URLError, ValueError) as err:
            raise RepoUnavailable(f"GitHub unreachable: {type(err).__name__}") from err
        if isinstance(data, dict) and data.get("errors"):
            raise RepoUnavailable(f"GitHub GraphQL error: {clip(str(data['errors']), 300)}")
        return data

    def _repo(self) -> str:
        quote = urllib.parse.quote
        return f"/repos/{quote(self.config.owner, safe='')}/{quote(self.config.name, safe='')}"

    def describe(self) -> dict[str, Any]:
        commit = self._request(
            f"{self._repo()}/commits/{urllib.parse.quote(self.config.ref, safe='')}"
        )
        return {"backend": "github", "repository": f"{self.config.owner}/{self.config.name}",
                "head": commit["sha"]}  # fmt: skip

    def read(self, path: str) -> str:
        quoted = urllib.parse.quote(path)
        ref = urllib.parse.quote(self.config.ref, safe="")
        data = self._request(f"{self._repo()}/contents/{quoted}?ref={ref}")
        if not isinstance(data, dict) or data.get("type") != "file":
            raise ToolError(f"{path!r} is not a file")
        if data.get("encoding") != "base64":  # files over 1 MB come without content
            raise ToolError(f"{path!r} is too large to read through the GitHub API")
        return base64.b64decode(data.get("content", "")).decode("utf-8", "replace")

    def blame(self, path: str, start: int, end: int) -> list[dict[str, Any]]:
        variables = {"owner": self.config.owner, "name": self.config.name,
                     "ref": self.config.ref, "path": path}  # fmt: skip
        data = self._request("/graphql", {"query": _BLAME_QUERY, "variables": variables})
        obj = ((data.get("data") or {}).get("repository") or {}).get("object") or {}
        if "blame" not in obj:
            raise ToolError(f"no blame for {path!r} at {self.config.ref}")
        text = lines_of(self.read(path))
        lines = []
        for rng in obj["blame"]["ranges"]:
            commit = rng["commit"]
            for n in range(max(start, rng["startingLine"]), min(end, rng["endingLine"]) + 1):
                lines.append(
                    {"line": n, "commit": commit["oid"], "author": commit["author"]["name"],
                     "date": commit["author"]["date"], "summary": commit["messageHeadline"],
                     "text": clip(text[n - 1], MAX_LINE_CHARS) if n <= len(text) else ""}
                )  # fmt: skip
        return sorted(lines, key=lambda line: line["line"])

    def log(self, path: str | None, limit: int) -> list[dict[str, Any]]:
        params = {"sha": self.config.ref, "per_page": str(limit)}
        if path:
            params["path"] = path
        items = self._request(f"{self._repo()}/commits?{urllib.parse.urlencode(params)}")
        commits = []
        for i, item in enumerate(items[:limit]):
            entry = {"sha": item["sha"], "author": item["commit"]["author"]["name"],
                     "date": item["commit"]["author"]["date"],
                     "subject": clip(item["commit"]["message"].split("\n")[0],
                                     MAX_SUBJECT_CHARS)}  # fmt: skip
            if i < FILES_FOR_COMMITS:  # one request per commit: only for the newest few
                detail = self._request(f"{self._repo()}/commits/{item['sha']}")
                files = [clip(f["filename"], MAX_PATH_CHARS) for f in detail.get("files", [])]
                entry |= {"files": files[:MAX_FILES], "files_total": len(files)}
            commits.append(entry)
        return commits

    def show(self, commit: str) -> dict[str, Any]:
        data = self._request(f"{self._repo()}/commits/{commit}")
        files = data.get("files", [])
        diff = "\n".join(f"--- {f['filename']}\n{f.get('patch', '')}" for f in files)
        return {
            "sha": data["sha"],
            "author": data["commit"]["author"]["name"],
            "date": data["commit"]["author"]["date"],
            "message": clip(data["commit"]["message"].strip(), MAX_MESSAGE_CHARS),
            "files": [
                {"status": f["status"], "path": clip(f["filename"], MAX_PATH_CHARS)}
                for f in files[:MAX_FILES]
            ],
            "files_total": len(files),
            "diff": clip(diff, MAX_DIFF_CHARS),
        }
