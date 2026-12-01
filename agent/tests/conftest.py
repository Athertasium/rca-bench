"""A tiny local HTTP server for testing HTTP-backed tools against real sockets."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

# handler(method, path, query, body) -> (status, json body)
Route = Callable[[str, str, dict[str, list[str]], Any], tuple[int, Any]]


class _Server:
    def __init__(self) -> None:
        self.route: Route = lambda method, path, query, body: (404, {"detail": "no route"})
        self.requests: list[tuple[str, str, dict[str, list[str]], Any, dict[str, str]]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self, method: str) -> None:
                parts = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body: Any = json.loads(raw) if raw else None
                except ValueError:  # e.g. OTLP protobuf: keep the bytes
                    body = raw
                query = parse_qs(parts.query)
                server.requests.append((method, parts.path, query, body, dict(self.headers)))
                status, payload = server.route(method, parts.path, query, body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)


@pytest.fixture
def http_server() -> Iterator[_Server]:
    server = _Server()
    server.thread.start()
    try:
        yield server
    finally:
        server.httpd.shutdown()
        server.httpd.server_close()
