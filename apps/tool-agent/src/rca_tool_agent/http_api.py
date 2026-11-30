"""Outbound HTTP for tools (stdlib ``urllib``), one CLIENT span per request."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from rca_tool_agent.telemetry import client_span, code_attributes

_DEFAULT_PORTS = {"http": 80, "https": 443}
MAX_BODY_BYTES = 1_000_000


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str, body: str) -> None:
        super().__init__(f"HTTP {status} from {url}: {body[:200]}")
        self.status = status


def redact(url: str) -> str:
    """``url`` without userinfo, query or fragment (they may carry credentials)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    netloc = f"{host}:{parts.port}" if parts.port else host
    return f"{parts.scheme}://{netloc}{parts.path}"


def get_json(url: str, timeout_s: float) -> Any:
    """GET ``url`` and decode its JSON body; non-2xx -> HttpError."""
    parts = urlsplit(url)
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        raise ValueError(f"URL {redact(url)!r} needs an http(s) scheme and a host")
    attributes = {
        "http.request.method": "GET",
        "url.full": redact(url),
        "server.address": parts.hostname,
        "server.port": parts.port or _DEFAULT_PORTS[parts.scheme],
        **code_attributes(get_json),
    }
    request = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310 - scheme checked
    with client_span("GET", attributes) as span:
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
                span.set_attribute("http.response.status_code", response.status)
                raw = response.read(MAX_BODY_BYTES)
        except urllib.error.HTTPError as err:
            span.set_attribute("http.response.status_code", err.code)
            span.set_attribute("error.type", str(err.code))
            body = err.read(2000).decode("utf-8", "replace")
            raise HttpError(err.code, redact(url), body) from err
        span.set_attribute("http.response.body.size", len(raw))
        return json.loads(raw)
