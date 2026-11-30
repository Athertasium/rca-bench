"""Query API over a migrated throwaway Postgres, filled through the real ingest path."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from rca_collector.query.api import create_query_app
from rca_collector.query.main import build_pool
from rca_collector.worker.rows import rows_from_entry
from rca_collector.worker.store import write_batch

from .otlp_factory import CHILD_ID, ROOT_ID, TRACE_ID, kv, log_record, logs_request, span
from .otlp_factory import traces_request as _traces_request

pytestmark = pytest.mark.integration

GRANDCHILD = bytes.fromhex("1111111111111111")
SIBLING = bytes.fromhex("2222222222222222")
ORPHAN = bytes.fromhex("3333333333333333")
MISSING = bytes.fromhex("4444444444444444")
TRACE_B = bytes.fromhex("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
TRACE_C = bytes.fromhex("cccccccccccccccccccccccccccccccc")
SPAN_B = bytes.fromhex("000000000000000b")
SPAN_C = bytes.fromhex("000000000000000c")

A, B, C = TRACE_ID.hex(), TRACE_B.hex(), TRACE_C.hex()


def _int_kv(key: str, value: int) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(int_value=value))


def _trace_a() -> list[Span]:
    root = span(ROOT_ID, name="agent.run", start=1_000, end=5_000)
    llm = span(CHILD_ID, parent=ROOT_ID, name="llm.call", start=1_100, end=1_900, error=True)
    llm.attributes.extend(
        [kv("gen_ai.request.model", "claude-x"), kv("gen_ai.operation.name", "chat")]
    )
    llm.events.append(
        Span.Event(
            time_unix_nano=1_800,
            name="exception",
            attributes=[kv("exception.type", "RateLimitError"), kv("exception.message", "429")],
        )
    )
    tool = span(GRANDCHILD, parent=CHILD_ID, name="parse_output", start=1_200, end=1_300)
    tool.attributes.extend([_int_kv("code.lineno", 88), kv("note", "88")])
    sibling = span(SIBLING, parent=ROOT_ID, name="retrieve", start=2_000, end=4_500)
    orphan = span(ORPHAN, parent=MISSING, name="late.child", start=1_050, end=1_060)
    return [root, llm, tool, sibling, orphan]


def _ingest(dsn: str) -> None:
    def tr(*spans: Span, service: str = "rag-qa") -> Any:
        return rows_from_entry(
            b"traces", _traces_request(*spans, service=service).SerializeToString()
        )

    logs = [
        log_record("root log", trace_id=TRACE_ID, span_id=ROOT_ID),
        log_record("llm warn", trace_id=TRACE_ID, span_id=CHILD_ID, severity=13),
        log_record("llm error", trace_id=TRACE_ID, span_id=CHILD_ID, severity=17),
        log_record("trace only", trace_id=TRACE_ID),
        log_record("unrelated"),
    ]
    for i, rec in enumerate(logs):
        rec.time_unix_nano = 1_000 + i * 100
    logs[3].time_unix_nano = 0  # falls back to observed time
    logs[3].observed_time_unix_nano = 1_050
    with psycopg.connect(dsn, autocommit=True) as c:
        write_batch(c, tr(*_trace_a()))
        write_batch(
            c, tr(span(SPAN_B, trace_id=TRACE_B, start=10_000, end=10_500), service="notes")
        )
        write_batch(c, tr(span(SPAN_C, trace_id=TRACE_C, start=20_000, end=20_100, error=True)))
        write_batch(c, rows_from_entry(b"logs", logs_request(*logs).SerializeToString(), "1-0"))


MakeClient = Callable[..., TestClient]


@pytest.fixture
def make_client(migrated_dsn: str) -> Iterator[MakeClient]:
    _ingest(migrated_dsn)
    with ExitStack() as stack:

        def make(**kwargs: Any) -> TestClient:
            app = create_query_app(build_pool(migrated_dsn, max_size=2), **kwargs)
            return stack.enter_context(TestClient(app))

        yield make


@pytest.fixture
def client(make_client: MakeClient) -> TestClient:
    return make_client()


def _ids(items: list[dict[str, Any]], key: str = "span_id") -> list[str]:
    return [i[key] for i in items]


# --- trace tree ---------------------------------------------------------------


def test_trace_tree(client: TestClient) -> None:
    r = client.get(f"/api/v1/traces/{A}")
    assert r.status_code == 200
    body = r.json()
    assert body["truncated"] is False
    trace = body["trace"]
    assert (trace["span_count"], trace["error_count"], trace["root_span_name"]) == (
        5,
        1,
        "agent.run",
    )
    assert trace["duration_ns"] == 4_000
    layout = [(s["name"], s["depth"], s["child_count"], s["is_orphan"]) for s in body["spans"]]
    assert layout == [
        ("agent.run", 0, 2, False),
        ("llm.call", 1, 1, False),
        ("parse_output", 2, 0, False),
        ("retrieve", 1, 0, False),
        ("late.child", 0, 0, True),
    ]
    llm = body["spans"][1]
    assert llm["status_code"] == "error"
    assert llm["facts"]["gen_ai_request_model"] == "claude-x"
    assert llm["facts"]["exception_type"] == "RateLimitError"
    assert "gen_ai_tool_name" not in llm["facts"]  # nulls omitted
    assert llm["events"][0]["name"] == "exception"
    assert llm["events"][0]["time"] == "1970-01-01T00:00:00.000001800Z"
    assert body["spans"][2]["attributes"]["code.lineno"] == 88


def test_trace_tree_truncated(make_client: MakeClient) -> None:
    # The error path (llm.call and its parent agent.run) is kept over earlier spans.
    body = make_client(max_trace_spans=2).get(f"/api/v1/traces/{A}").json()
    assert (body["truncated"], body["omitted_spans"]) == (True, 3)
    layout = [(s["name"], s["depth"], s["child_count"]) for s in body["spans"]]
    assert layout == [("agent.run", 0, 1), ("llm.call", 1, 0)]
    assert body["spans"][1]["events"][0]["name"] == "exception"


def test_truncated_parent_is_not_reported_as_orphan(make_client: MakeClient) -> None:
    # 4 spans: error path (2) + earliest others (late.child 1050, parse_output 1200)
    body = make_client(max_trace_spans=4).get(f"/api/v1/traces/{A}").json()
    flags = {s["name"]: (s["is_orphan"], s["parent_omitted"]) for s in body["spans"]}
    assert flags == {
        "agent.run": (False, False),
        "llm.call": (False, False),
        "parse_output": (False, False),
        "late.child": (True, False),  # its parent was never ingested
    }
    body = make_client(max_trace_spans=1).get(f"/api/v1/traces/{A}").json()
    # failure path is 2 long; with room for 1 the earliest error-path span wins
    assert [s["name"] for s in body["spans"]] == ["agent.run"]


def test_parent_omitted_flag(make_client: MakeClient, migrated_dsn: str) -> None:
    extra = span(bytes.fromhex("5555555555555555"), parent=SIBLING, name="leaf", start=900, end=950)
    with psycopg.connect(migrated_dsn, autocommit=True) as c:
        batch = rows_from_entry(b"traces", _traces_request(extra).SerializeToString())
        write_batch(c, batch)
    # keeps error path (agent.run, llm.call) + earliest (leaf 900): retrieve is cut
    body = make_client(max_trace_spans=3).get(f"/api/v1/traces/{A}").json()
    leaf = next(s for s in body["spans"] if s["name"] == "leaf")
    assert (leaf["is_orphan"], leaf["parent_omitted"], leaf["depth"]) == (False, True, 0)


def test_trace_id_is_case_insensitive(client: TestClient) -> None:
    assert client.get(f"/api/v1/traces/{A.upper()}").status_code == 200


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/api/v1/traces/" + "f" * 32, 404),
        ("/api/v1/traces/xyz", 422),
        ("/api/v1/traces/" + "a" * 33, 422),
        (f"/api/v1/traces/{A}/spans/{'e' * 16}", 404),
        (f"/api/v1/traces/{A}/spans/zz", 422),
    ],
)
def test_not_found_and_invalid_ids(client: TestClient, path: str, status: int) -> None:
    assert client.get(path).status_code == status


# --- list traces --------------------------------------------------------------


def test_list_failed_traces_newest_first(client: TestClient) -> None:
    body = client.get("/api/v1/traces", params={"failed": True}).json()
    assert _ids(body["items"], "trace_id") == [C, A]
    assert body["next_cursor"] is None
    assert body["items"][1]["start_time"] == "1970-01-01T00:00:00.000001000Z"


def test_list_traces_filters(client: TestClient) -> None:
    def ids(**params: Any) -> list[str]:
        return _ids(client.get("/api/v1/traces", params=params).json()["items"], "trace_id")

    assert ids() == [C, B, A]
    assert ids(service="notes") == [B]
    assert ids(since_ns=10_000) == [C, B]
    assert ids(until_ns=10_000) == [A]


def test_list_traces_pagination(client: TestClient) -> None:
    seen: list[str] = []
    cursor = None
    for _ in range(5):
        params: dict[str, Any] = {"limit": 1}
        if cursor:
            params["cursor"] = cursor
        body = client.get("/api/v1/traces", params=params).json()
        seen += _ids(body["items"], "trace_id")
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert seen == [C, B, A]


@pytest.mark.parametrize("url", ["/api/v1/traces", "/api/v1/spans", f"/api/v1/traces/{A}/logs"])
def test_invalid_cursor_is_400(client: TestClient, url: str) -> None:
    r = client.get(url, params={"cursor": "garbage!"})
    assert r.status_code == 400
    assert "invalid cursor" in r.json()["detail"]


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 201}, {"since_ns": -1}])
def test_bad_list_params_are_422(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/api/v1/traces", params=params).status_code == 422


# --- span search --------------------------------------------------------------


def _search(client: TestClient, **params: Any) -> list[str]:
    r = client.get("/api/v1/spans", params=params)
    assert r.status_code == 200, r.text
    return [s["name"] for s in r.json()["items"]]


@pytest.mark.parametrize(
    ("params", "names"),
    [
        ({"status": "error"}, ["retrieve", "llm.call"]),  # trace C's root is also "retrieve"
        ({"status": "error", "service": "rag-qa", "until_ns": 10_000}, ["llm.call"]),
        ({"name_contains": "LLM"}, ["llm.call"]),
        ({"name_contains": "%"}, []),  # LIKE wildcards are literal
        ({"name": "agent.run"}, ["agent.run"]),
        ({"model": "claude-x"}, ["llm.call"]),
        ({"exception_type": "RateLimitError"}, ["llm.call"]),
        ({"attr": "code.lineno=88"}, ["parse_output"]),
        ({"attr": "note=88"}, ["parse_output"]),  # string attr matches too
        ({"attr": ["code.lineno=88", "note=nope"]}, []),  # filters are ANDed
        ({"attr": "code.lineno=89"}, []),
        ({"min_duration_ns": 2_500, "service": "rag-qa"}, ["retrieve", "agent.run"]),
        ({"trace_id": A, "order": "asc"}, ["agent.run", "late.child", "llm.call",
                                           "parse_output", "retrieve"]),
        ({"trace_id": B.upper()}, ["retrieve"]),
    ],
)  # fmt: skip
def test_search_spans(client: TestClient, params: dict[str, Any], names: list[str]) -> None:
    assert _search(client, **params) == names


def test_search_spans_pagination_both_orders(client: TestClient) -> None:
    for order in ("asc", "desc"):
        seen: list[str] = []
        cursor = None
        while True:
            params: dict[str, Any] = {"trace_id": A, "order": order, "limit": 2}
            if cursor:
                params["cursor"] = cursor
            body = client.get("/api/v1/spans", params=params).json()
            seen += _ids(body["items"])
            cursor = body["next_cursor"]
            if cursor is None:
                break
        full = _ids(
            client.get("/api/v1/spans", params={"trace_id": A, "order": order}).json()["items"]
        )
        assert seen == full
        assert len(seen) == 5


@pytest.mark.parametrize(
    "params",
    [
        {"status": "broken"},
        {"order": "sideways"},
        {"attr": "novalue"},
        {"attr": [f"k{i}=v" for i in range(11)]},
        {"min_http_status": 99},
        {"trace_id": "nothex"},
    ],
)
def test_search_spans_rejects_bad_params(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/api/v1/spans", params=params).status_code == 422


# --- span detail ----------------------------------------------------------------


def test_get_span_detail(client: TestClient) -> None:
    r = client.get(f"/api/v1/traces/{A}/spans/{CHILD_ID.hex().upper()}")
    assert r.status_code == 200
    s = r.json()
    assert (s["name"], s["parent_span_id"], s["duration_ns"]) == ("llm.call", ROOT_ID.hex(), 800)
    assert s["resource_attributes"] == {"service.name": "rag-qa"}
    assert s["attributes"]["gen_ai.request.model"] == "claude-x"
    assert [e["name"] for e in s["events"]] == ["exception"]
    assert s["links"] == []


# --- logs -------------------------------------------------------------------------


def _logs(client: TestClient, trace: str = A, **params: Any) -> list[str]:
    r = client.get(f"/api/v1/traces/{trace}/logs", params=params)
    assert r.status_code == 200, r.text
    return [entry["body"] for entry in r.json()["items"]]


def test_logs_for_trace_ordered_by_time(client: TestClient) -> None:
    assert _logs(client) == ["root log", "trace only", "llm warn", "llm error"]


def test_logs_for_span(client: TestClient) -> None:
    assert _logs(client, span_id=CHILD_ID.hex()) == ["llm warn", "llm error"]
    assert _logs(client, span_id=CHILD_ID.hex(), min_severity=17) == ["llm error"]


def test_logs_for_unknown_trace_is_empty(client: TestClient) -> None:
    assert _logs(client, trace="f" * 32) == []


def test_logs_pagination(client: TestClient) -> None:
    seen: list[str] = []
    cursor = None
    while True:
        params: dict[str, Any] = {"limit": 3}
        if cursor:
            params["cursor"] = cursor
        body = client.get(f"/api/v1/traces/{A}/logs", params=params).json()
        seen += [e["body"] for e in body["items"]]
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert seen == ["root log", "trace only", "llm warn", "llm error"]


def test_log_entry_shape(client: TestClient) -> None:
    [entry] = client.get(f"/api/v1/traces/{A}/logs", params={"min_severity": 17}).json()["items"]
    assert entry["severity_number"] == 17
    assert entry["span_id"] == CHILD_ID.hex()
    assert entry["service_name"] == "rag-qa"
    assert entry["time"] == "1970-01-01T00:00:00.000001200Z"


# --- health / failure modes --------------------------------------------------------


@pytest.mark.parametrize(
    "params", [{"service": "a\x00b"}, {"attr": "k=a\x00"}, {"name_contains": "\x00"}]
)
def test_nul_bytes_are_400(client: TestClient, params: dict[str, Any]) -> None:
    r = client.get("/api/v1/spans", params=params)
    assert r.status_code == 400
    assert "invalid parameter" in r.json()["detail"]


def test_infinite_attr_value_is_not_sent_as_number(client: TestClient) -> None:
    assert _search(client, attr="code.lineno=1e999") == []


def test_healthz(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


def test_database_down_is_503() -> None:
    pool = build_pool("postgresql://rca:rca@127.0.0.1:1/rca?connect_timeout=1", timeout_s=0.5)
    with TestClient(create_query_app(pool)) as c:
        r = c.get(f"/api/v1/traces/{A}")
        assert r.status_code == 503
        assert r.headers["retry-after"] == "5"
        assert c.get("/healthz").status_code == 503


def test_connections_are_read_only(migrated_dsn: str) -> None:
    pool = build_pool(migrated_dsn, max_size=1)
    with pool:
        pool.wait()
        with pool.connection() as conn, pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("DELETE FROM traces")


def test_statement_timeout_is_503(make_client: MakeClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from rca_collector.query import repo

    def slow(*_: Any) -> Any:
        raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")

    monkeypatch.setattr(repo, "get_trace", slow)
    r = make_client().get(f"/api/v1/traces/{A}")
    assert r.status_code == 503
    assert "timed out" in r.json()["detail"]


def test_statement_timeout_applies_to_pool_connections(migrated_dsn: str) -> None:
    pool = build_pool(migrated_dsn, max_size=1, statement_timeout_ms=50)
    with pool, pool.connection() as conn, pytest.raises(psycopg.errors.QueryCanceled):
        conn.execute("SELECT pg_sleep(1)")
