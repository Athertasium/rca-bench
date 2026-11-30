"""OpenAI-compatible HTTP API + stubs + admin endpoints.

Request flow: parse (400) -> count faults + log call as in flight -> fault delay ->
auth (401) -> fault status/malformed -> unknown model (404) -> recorded reply.
A fault injector verifies its fault via ``GET /_admin/faults/stats`` (matched /
fired / applied counters, never evicted) or ``GET /_admin/calls?fault=<id>``.

Note: the openai SDKs retry 408/409/429/5xx themselves (2 retries by default), so
one logical request can count as several calls; set ``should_retry: false`` on a
fault to send ``x-should-retry: false`` and stop that.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from rca_mock_llm.config import ConfigError, Fault, Malformed, parse_faults
from rca_mock_llm.embeddings import DEFAULT_DIM, MAX_DIM, embed, to_base64
from rca_mock_llm.engine import Decision, MockEngine
from rca_mock_llm.openai_format import (
    chat_completion,
    count_tokens,
    default_reply,
    embeddings_list,
    error_body,
)
from rca_mock_llm.request_view import (
    BadRequestError,
    RequestView,
    chat_view,
    embedding_inputs,
    embeddings_view,
    stub_view,
)

MAX_BODY_BYTES = 8 * 1024 * 1024
INVALID_BODY = b'{"id": "chatcmpl-mock", "object": "chat.completion", "choices": [{"ind'


def _error(status: int, message: str, seq: int | None = None, **kw: Any) -> JSONResponse:
    headers = {"x-request-id": f"req_mock_{seq}"} if seq is not None else {}
    retry_after = kw.get("retry_after_s")
    if retry_after is not None:
        headers["retry-after"] = f"{retry_after:g}"
        headers["retry-after-ms"] = str(round(retry_after * 1000))
    should_retry = kw.get("should_retry")
    if should_retry is not None:
        headers["x-should-retry"] = "true" if should_retry else "false"
    body = error_body(status, message, kw.get("param"), kw.get("code"))
    return JSONResponse(body, status, headers=headers)


def _ok(body: Any, seq: int) -> JSONResponse:
    return JSONResponse(body, headers={"x-request-id": f"req_mock_{seq}"})


async def _json_body(request: Request) -> dict[str, Any]:
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise BadRequestError(f"request body over {MAX_BODY_BYTES} bytes")
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        raise BadRequestError(f"request body over {MAX_BODY_BYTES} bytes")
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as err:
        raise BadRequestError(f"invalid JSON body: {err}") from err
    if not isinstance(body, dict):
        raise BadRequestError("JSON body must be an object")
    return body


def _authorized(request: Request) -> bool:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return scheme.lower() == "bearer" and bool(token.strip())


def _fault_response(fault: Fault, seq: int) -> Response | None:
    if fault.status is not None:
        message = fault.message or f"mock-llm injected fault {fault.id}"
        return _error(
            fault.status,
            message,
            seq,
            retry_after_s=fault.retry_after_s,
            code=fault.code,
            should_retry=fault.should_retry,
        )
    if fault.malformed is Malformed.INVALID_BODY:
        return Response(INVALID_BODY, 200, media_type="application/json")
    return None


class _Guard:
    """Shared steps before an endpoint builds its reply."""

    def __init__(self, engine: MockEngine, require_auth: bool) -> None:
        self.engine = engine
        self.require_auth = require_auth

    async def run(
        self, request: Request, view: RequestView, *, auth: bool, check_model: bool
    ) -> tuple[Decision, Response | None]:
        decision = self.engine.decide(view)
        fault = decision.fault
        if fault is not None and fault.delay_ms:
            await asyncio.sleep(fault.delay_ms / 1000)
        early: Response | None = None
        if auth and self.require_auth and not _authorized(request):
            early = _error(401, "Incorrect API key provided.", decision.seq)
        elif fault is not None:
            early = _fault_response(fault, decision.seq)
        if early is None and check_model and not self.engine.knows_model(view.model):
            msg = f"The model `{view.model}` does not exist or you do not have access to it."
            early = _error(404, msg, decision.seq, param="model")
        if early is not None:
            self.engine.complete(decision, rule=None, status=early.status_code)
        return decision, early


def create_app(
    engine: MockEngine, *, require_auth: bool = True, embed_dim: int = DEFAULT_DIM
) -> FastAPI:
    app = FastAPI(title="rca mock-llm", docs_url=None, redoc_url=None)
    guard = _Guard(engine, require_auth)

    @app.exception_handler(BadRequestError)
    async def _bad_request(_: Request, err: BadRequestError) -> JSONResponse:
        return _error(400, str(err), param=err.param)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        data = [_model_obj(m) for m in engine.config.models]
        return {"object": "list", "data": data}

    @app.get("/v1/models/{model}")
    async def get_model(model: str) -> Any:
        if not engine.knows_model(model):
            return _error(404, f"The model `{model}` does not exist.", param="model")
        return _model_obj(model)

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        view = chat_view(await _json_body(request))
        decision, early = await guard.run(request, view, auth=True, check_model=True)
        if early is not None:
            return early
        rule = engine.chat_rule(view)
        reply = rule.reply if rule else default_reply(view)
        fault = decision.fault
        malformed = fault.malformed if fault else None
        body, changed = chat_completion(view, reply, str(decision.occurrence), malformed)
        # A fault that reaches here is a delay and/or malformed one; it counts as applied
        # only if it actually changed the response (a no-op malformed is reported).
        applied = (changed or fault.delay_ms > 0) if fault else None
        engine.complete(
            decision, rule=rule.id if rule else "default", status=200, fault_applied=applied
        )
        return _ok(body, decision.seq)

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        body = await _json_body(request)
        view = embeddings_view(body)
        dim, encoding = _embedding_options(body, embed_dim)
        decision, early = await guard.run(request, view, auth=True, check_model=True)
        if early is not None:
            return early
        inputs = embedding_inputs(body)
        vectors = [embed(text, dim) for text in inputs]
        encoded: list[Any] = [to_base64(v) for v in vectors] if encoding == "base64" else vectors
        tokens = sum(count_tokens(t) for t in inputs)
        engine.complete(decision, rule=None, status=200)
        return _ok(embeddings_list(view.model, encoded, tokens), decision.seq)

    @app.api_route("/stub/{name}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def stub(name: str, request: Request) -> Response:
        view = stub_view(name)
        decision, early = await guard.run(request, view, auth=False, check_model=False)
        if early is not None:
            return early
        reply = engine.config.stubs.get(name)
        if reply is None:
            engine.complete(decision, rule=None, status=404)
            return _error(404, f"no stub named {name!r}", decision.seq)
        engine.complete(decision, rule=name, status=reply.status)
        return JSONResponse(reply.body, reply.status)

    _add_admin_routes(app, engine)
    return app


def _embedding_options(body: dict[str, Any], default_dim: int) -> tuple[int, str]:
    dim = body.get("dimensions", default_dim)
    if isinstance(dim, bool) or not isinstance(dim, int) or not 1 <= dim <= MAX_DIM:
        raise BadRequestError(f"dimensions must be an integer 1..{MAX_DIM}", "dimensions")
    encoding = body.get("encoding_format") or "float"
    if encoding not in ("float", "base64"):
        raise BadRequestError("encoding_format must be float or base64", "encoding_format")
    return dim, encoding


def _model_obj(model: str) -> dict[str, Any]:
    return {"id": model, "object": "model", "created": 0, "owned_by": "mock-llm"}


def _add_admin_routes(app: FastAPI, engine: MockEngine) -> None:
    @app.get("/_admin/calls")
    async def calls(since_seq: int = 0, fault: str | None = None) -> dict[str, Any]:
        """Logged calls (oldest first; ``status`` null = in flight). ``dropped`` counts
        records evicted from the bounded log since the last reset."""
        records = engine.calls(since_seq=since_seq, fault=fault)
        return {"calls": [c.as_dict() for c in records], "dropped": engine.dropped()}

    @app.get("/_admin/faults/stats")
    async def fault_stats() -> dict[str, Any]:
        return {"faults": {fid: s.as_dict() for fid, s in engine.fault_stats().items()}}

    @app.post("/_admin/reset")
    async def reset() -> dict[str, str]:
        engine.reset()
        return {"status": "reset"}

    @app.get("/_admin/faults")
    async def get_faults() -> dict[str, Any]:
        return {"faults": [f.model_dump(mode="json") for f in engine.config.faults]}

    @app.put("/_admin/faults")
    async def put_faults(request: Request) -> Response:
        """Replace all faults (JSON list; [] clears them). Resets fault counters."""
        try:
            faults = parse_faults(json.loads(await request.body()))
        except (ValueError, ConfigError) as err:
            return _error(400, f"invalid faults: {err}")
        engine.replace_faults(faults)
        return JSONResponse({"faults": [f.id for f in faults]})
