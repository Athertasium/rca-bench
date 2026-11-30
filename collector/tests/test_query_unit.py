"""Pure parts of the query API: tree ordering, cursors, time formatting, attr filters."""

from dataclasses import dataclass

import pytest
from fastapi import HTTPException

from rca_collector.query.api import parse_attr_filter
from rca_collector.query.cursor import InvalidCursorError, decode_cursor, encode_cursor
from rca_collector.query.models import ns_to_iso
from rca_collector.query.repo import escape_like
from rca_collector.query.tree import order_tree


@dataclass(frozen=True)
class S:
    span_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int = 0


def _layout(spans: list[S]) -> list[tuple[str, int, int, bool]]:
    return [
        (spans[p.index].span_id, p.depth, p.child_count, p.is_orphan) for p in order_tree(spans)
    ]


# --- tree ---------------------------------------------------------------------


def test_tree_depth_first_children_by_start_time() -> None:
    spans = [
        S("c2", "root", 30),
        S("g1", "c1", 25),
        S("root", None, 10),
        S("c1", "root", 20),
    ]
    assert _layout(spans) == [
        ("root", 0, 2, False),
        ("c1", 1, 1, False),
        ("g1", 2, 0, False),
        ("c2", 1, 0, False),
    ]


def test_tree_ties_broken_by_span_id() -> None:
    spans = [S("b", "r", 5), S("a", "r", 5), S("r", None, 1)]
    assert [x[0] for x in _layout(spans)] == ["r", "a", "b"]


def test_start_time_ties_broken_by_end_time() -> None:
    spans = [S("a", "r", 5, 9), S("b", "r", 5, 7), S("r", None, 1, 10)]
    assert [x[0] for x in _layout(spans)] == ["r", "b", "a"]


def test_missing_parent_and_self_parent_become_orphan_roots() -> None:
    spans = [S("root", None, 10), S("lost", "gone", 5), S("self", "self", 20)]
    assert _layout(spans) == [
        ("lost", 0, 0, True),
        ("root", 0, 0, False),
        ("self", 0, 0, True),
    ]


def test_cycle_is_still_returned_once_each() -> None:
    spans = [S("a", "b", 2), S("b", "a", 1), S("root", None, 0)]
    out = _layout(spans)
    assert out[0] == ("root", 0, 0, False)
    assert out[1:] == [("b", 0, 1, True), ("a", 1, 0, False)]


def test_deep_chain_has_no_recursion_limit() -> None:
    n = 5_000
    spans = [S("s0", None, 0)] + [S(f"s{i}", f"s{i - 1}", i) for i in range(1, n)]
    out = order_tree(spans)
    assert len(out) == n
    assert out[-1].depth == n - 1


def test_empty_tree() -> None:
    assert order_tree([]) == []


# --- cursors ------------------------------------------------------------------


def test_cursor_round_trip() -> None:
    c = encode_cursor(123, "abc")
    assert "=" not in c
    assert decode_cursor(c, (int, str)) == (123, "abc")


@pytest.mark.parametrize(
    "cursor",
    [
        "!!!",
        "bm90IGpzb24",  # "not json"
        encode_cursor(1),  # wrong arity
        encode_cursor("1", "x"),  # wrong type
        "W3RydWUsIngiXQ",  # [true,"x"]: bool is not an int here
        "A" * 600,
    ],
)
def test_bad_cursors_rejected(cursor: str) -> None:
    with pytest.raises(InvalidCursorError):
        decode_cursor(cursor, (int, str))


# --- formatting / parsing -----------------------------------------------------


def test_ns_to_iso_keeps_nanoseconds() -> None:
    assert ns_to_iso(1_700_000_000_123_456_789) == "2023-11-14T22:13:20.123456789Z"
    assert ns_to_iso(0) == "1970-01-01T00:00:00.000000000Z"
    assert ns_to_iso(None) is None


def test_escape_like() -> None:
    assert escape_like(r"50%_a\b") == r"50\%\_a\\b"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("code.lineno=88", ("code.lineno", ("88", 88))),
        ("flag=true", ("flag", ("true", True))),
        ("ratio=0.5", ("ratio", ("0.5", 0.5))),
        ("model=gpt", ("model", ("gpt",))),
        ("q=a=b", ("q", ("a=b",))),
        ("empty=", ("empty", ("",))),
        ('s="x"', ("s", ('"x"',))),  # JSON strings stay literal
        ("n=NaN", ("n", ("NaN",))),
        ("n=1e999", ("n", ("1e999",))),  # inf is not valid JSON for Postgres
        ("n=-Infinity", ("n", ("-Infinity",))),
    ],
)
def test_parse_attr_filter(raw: str, expected: tuple[str, tuple[object, ...]]) -> None:
    assert parse_attr_filter(raw) == expected


@pytest.mark.parametrize("raw", ["novalue", "=x"])
def test_parse_attr_filter_rejects(raw: str) -> None:
    with pytest.raises(HTTPException) as err:
        parse_attr_filter(raw)
    assert err.value.status_code == 422


def test_query_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from rca_collector.query.main import QuerySettings

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit):
        QuerySettings.from_env()
    monkeypatch.setenv("DATABASE_URL", "postgresql://x/y")
    monkeypatch.setenv("QUERY_PORT", "9000")
    monkeypatch.setenv("QUERY_MAX_TRACE_SPANS", "10")
    s = QuerySettings.from_env()
    assert (s.database_url, s.port, s.max_trace_spans, s.host) == (
        "postgresql://x/y", 9000, 10, "127.0.0.1",
    )  # fmt: skip
    monkeypatch.setenv("QUERY_PORT", "nope")
    with pytest.raises(ValueError, match="QUERY_PORT"):
        QuerySettings.from_env()
