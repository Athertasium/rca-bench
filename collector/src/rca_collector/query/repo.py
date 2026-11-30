"""SQL for the query API. Every function takes an open psycopg connection.

All dynamic SQL is composed from code constants (``psycopg.sql``); user input
only ever travels as bound parameters. Lists use keyset pagination: fetch
``limit + 1`` rows, return ``limit``, and encode the last row's sort key.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from rca_collector.normalize import SpanFacts
from rca_collector.query.cursor import decode_cursor, encode_cursor
from rca_collector.query.models import (
    LogEntry,
    Page,
    SpanDetail,
    SpanEvent,
    SpanSummary,
    TraceSummary,
    TraceTree,
    TreeSpan,
    ns_to_iso,
)
from rca_collector.query.tree import TreePosition, order_tree

Conn = psycopg.Connection[Any]
Order = Literal["asc", "desc"]
SpanStatus = Literal["unset", "ok", "error"]

_FACT_COLUMNS = tuple(f.name for f in fields(SpanFacts))
_SUMMARY_COLUMNS = (
    "trace_id", "span_id", "parent_span_id", "name", "kind", "status_code", "status_message",
    "service_name", "start_ns", "end_ns", "duration_ns", *_FACT_COLUMNS,
)  # fmt: skip
_DETAIL_COLUMNS = (
    "scope_name", "scope_version", "trace_state", "attributes", "resource_attributes", "links",
    "dropped_attributes_count", "dropped_events_count", "dropped_links_count",
)  # fmt: skip
_TRACE_COLUMNS = sql.SQL(
    "trace_id, service_name, root_span_id, root_span_name, start_ns, end_ns,"
    " span_count, error_count"
)
_LOG_COLUMNS = sql.SQL(
    "id, time_ns, observed_time_ns, severity_number, severity_text, body, trace_id, span_id,"
    " service_name, scope_name, attributes, COALESCE(time_ns, observed_time_ns, 0) AS sort_ns"
)


def _cols(names: Sequence[str]) -> sql.Composable:
    return sql.SQL(", ").join(sql.Identifier(n) for n in names)


def _where(conds: list[sql.Composable]) -> sql.Composable:
    return sql.SQL("WHERE ") + sql.SQL(" AND ").join(conds) if conds else sql.SQL("")


def _rows(
    conn: Conn, query: sql.Composed | sql.SQL, params: Sequence[Any] | dict[str, Any]
) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(query, params)
        return cur.fetchall()


def _page[T](items: list[T], limit: int, key: Any) -> Page[T]:
    if len(items) <= limit:
        return Page(items=items, next_cursor=None)
    kept = items[:limit]
    return Page(items=kept, next_cursor=encode_cursor(*key(kept[-1])))


# --- row mapping --------------------------------------------------------------


def _summary_fields(row: dict[str, Any]) -> dict[str, Any]:
    out = {c: row[c] for c in _SUMMARY_COLUMNS if c not in _FACT_COLUMNS}
    out["start_time"] = ns_to_iso(row["start_ns"])
    out["facts"] = {c: row[c] for c in _FACT_COLUMNS if row[c] is not None}
    return out


def _trace_summary(row: dict[str, Any]) -> TraceSummary:
    start, end = row["start_ns"], row["end_ns"]
    duration = end - start if start is not None and end is not None else None
    return TraceSummary(**row, duration_ns=duration, start_time=ns_to_iso(start))


def _event(row: dict[str, Any]) -> SpanEvent:
    return SpanEvent(**row, time=ns_to_iso(row["time_ns"]))


def _log(row: dict[str, Any]) -> LogEntry:
    fields_ = {k: v for k, v in row.items() if k != "sort_ns"}
    return LogEntry(**fields_, time=ns_to_iso(row["time_ns"] or row["observed_time_ns"]))


# --- traces -------------------------------------------------------------------


@dataclass(frozen=True)
class TraceQuery:
    failed: bool = False  # only traces with at least one span in status ERROR
    service: str | None = None  # service of the root (or earliest) span
    since_ns: int | None = None
    until_ns: int | None = None
    limit: int = 50
    cursor: str | None = None


def list_traces(conn: Conn, q: TraceQuery) -> Page[TraceSummary]:
    """Newest first (by trace start).

    A trace's start_ns is recomputed as late spans arrive (the root usually comes
    last), so a trace still being ingested can move between pages.
    """
    conds: list[sql.Composable] = [sql.SQL("start_ns IS NOT NULL")]
    params: list[Any] = []
    if q.failed:
        conds.append(sql.SQL("error_count > 0"))
    if q.service is not None:
        conds.append(sql.SQL("service_name = %s"))
        params.append(q.service)
    _time_range(conds, params, "start_ns", q.since_ns, q.until_ns)
    if q.cursor is not None:
        start, trace_id = decode_cursor(q.cursor, (int, str))
        conds.append(sql.SQL("(start_ns, trace_id) < (%s, %s)"))
        params += [start, trace_id]
    query = sql.SQL(
        "SELECT {cols} FROM traces {where} ORDER BY start_ns DESC, trace_id DESC LIMIT %s"
    ).format(cols=_TRACE_COLUMNS, where=_where(conds))
    rows = _rows(conn, query, [*params, q.limit + 1])
    items = [_trace_summary(r) for r in rows]
    return _page(items, q.limit, lambda t: (t.start_ns, t.trace_id))


def _time_range(
    conds: list[sql.Composable],
    params: list[Any],
    column: str,
    since_ns: int | None,
    until_ns: int | None,
) -> None:
    if since_ns is not None:
        conds.append(sql.SQL("{} >= %s").format(sql.Identifier(column)))
        params.append(since_ns)
    if until_ns is not None:
        conds.append(sql.SQL("{} < %s").format(sql.Identifier(column)))
        params.append(until_ns)


# Which spans a truncated trace keeps: every error span (up to max_spans) and all of
# its ancestors first, so the failure path is never cut; then the earliest spans.
# UNION (not UNION ALL) de-duplicates, which also terminates on parent cycles.
_PICK_SPANS = sql.SQL("""
WITH RECURSIVE failure_path AS (
    (SELECT span_id, parent_span_id FROM spans
     WHERE trace_id = %(t)s AND status_code = 'error' ORDER BY start_ns, span_id LIMIT %(n)s)
    UNION
    SELECT p.span_id, p.parent_span_id
    FROM spans p JOIN failure_path f ON p.trace_id = %(t)s AND p.span_id = f.parent_span_id
)
SELECT {cols}, attributes FROM spans
WHERE trace_id = %(t)s
ORDER BY span_id IN (SELECT span_id FROM failure_path) DESC, start_ns, span_id
LIMIT %(n)s
""")


def get_trace(conn: Conn, trace_id: str, max_spans: int) -> TraceTree | None:
    """The trace's spans ordered as a tree, with their events.

    At most ``max_spans`` spans: error spans and their ancestors first, then the
    earliest. ``omitted_spans`` counts the rest; a kept span whose parent was
    omitted is marked ``parent_omitted`` (not ``is_orphan``).
    """
    trace_rows = _rows(
        conn, sql.SQL("SELECT {} FROM traces WHERE trace_id = %s").format(_TRACE_COLUMNS),
        [trace_id],
    )  # fmt: skip
    if not trace_rows:
        return None
    trace = _trace_summary(trace_rows[0])
    span_rows = _rows(
        conn, _PICK_SPANS.format(cols=_cols(_SUMMARY_COLUMNS)), {"t": trace_id, "n": max_spans}
    )
    kept = {r["span_id"] for r in span_rows}
    omitted = max(trace.span_count - len(span_rows), 0)
    events = _events_by_span(conn, trace_id, sorted(kept))
    cut_parents = _existing(conn, trace_id, _missing_parents(span_rows, kept)) if omitted else set()
    keys = [
        _SpanKey(r["span_id"], r["parent_span_id"], r["start_ns"], r["end_ns"]) for r in span_rows
    ]
    tree = [_tree_span(span_rows[p.index], p, cut_parents, events) for p in order_tree(keys)]
    return TraceTree(trace=trace, spans=tree, truncated=omitted > 0, omitted_spans=omitted)


def _tree_span(
    row: dict[str, Any],
    pos: TreePosition,
    cut_parents: set[str],
    events: dict[str, list[SpanEvent]],
) -> TreeSpan:
    parent_omitted = row["parent_span_id"] in cut_parents
    return TreeSpan(
        **_summary_fields(row),
        depth=pos.depth,
        child_count=pos.child_count,
        is_orphan=pos.is_orphan and not parent_omitted,
        parent_omitted=parent_omitted,
        attributes=row["attributes"],
        events=events.get(row["span_id"], []),
    )


def _missing_parents(span_rows: list[dict[str, Any]], kept: set[str]) -> list[str]:
    return sorted({p for r in span_rows if (p := r["parent_span_id"]) and p not in kept})


def _existing(conn: Conn, trace_id: str, span_ids: list[str]) -> set[str]:
    if not span_ids:
        return set()
    rows = _rows(
        conn,
        sql.SQL("SELECT span_id FROM spans WHERE trace_id = %s AND span_id = ANY(%s)"),
        [trace_id, span_ids],
    )
    return {r["span_id"] for r in rows}


@dataclass(frozen=True)
class _SpanKey:
    span_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int


def _events_by_span(conn: Conn, trace_id: str, span_ids: list[str]) -> dict[str, list[SpanEvent]]:
    rows = _rows(
        conn,
        sql.SQL(
            "SELECT span_id, event_index, name, time_ns, attributes, dropped_attributes_count"
            " FROM span_events WHERE trace_id = %s AND span_id = ANY(%s)"
            " ORDER BY span_id, event_index"
        ),
        [trace_id, span_ids],
    )
    out: dict[str, list[SpanEvent]] = {}
    for r in rows:
        out.setdefault(r.pop("span_id"), []).append(_event(r))
    return out


# --- spans --------------------------------------------------------------------


def get_span(conn: Conn, trace_id: str, span_id: str) -> SpanDetail | None:
    rows = _rows(
        conn,
        sql.SQL("SELECT {cols} FROM spans WHERE trace_id = %s AND span_id = %s").format(
            cols=_cols((*_SUMMARY_COLUMNS, *_DETAIL_COLUMNS))
        ),
        [trace_id, span_id],
    )
    if not rows:
        return None
    row = rows[0]
    events = _events_by_span(conn, trace_id, [span_id]).get(span_id, [])
    detail = {c: row[c] for c in _DETAIL_COLUMNS}
    return SpanDetail(**_summary_fields(row), **detail, events=events)


@dataclass(frozen=True)
class SpanQuery:
    trace_id: str | None = None
    service: str | None = None
    name: str | None = None  # exact
    name_contains: str | None = None  # case-insensitive substring
    status: SpanStatus | None = None
    exception_type: str | None = None
    error_type: str | None = None
    min_http_status: int | None = None
    model: str | None = None  # gen_ai request model
    tool: str | None = None
    deployment_id: str | None = None
    service_version: str | None = None
    min_duration_ns: int | None = None
    # each (key, candidates): attributes[key] equals one of the candidate JSON values
    attributes: tuple[tuple[str, tuple[Any, ...]], ...] = ()
    since_ns: int | None = None
    until_ns: int | None = None
    order: Order = "desc"
    limit: int = 50
    cursor: str | None = None


_EQ_FILTERS = (
    ("trace_id", "trace_id"),
    ("service", "service_name"),
    ("name", "name"),
    ("status", "status_code"),
    ("exception_type", "exception_type"),
    ("error_type", "error_type"),
    ("model", "gen_ai_request_model"),
    ("tool", "gen_ai_tool_name"),
    ("deployment_id", "deployment_id"),
    ("service_version", "service_version"),
)


def escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _span_conds(q: SpanQuery) -> tuple[list[sql.Composable], list[Any]]:
    conds: list[sql.Composable] = []
    params: list[Any] = []
    for attr, column in _EQ_FILTERS:
        value = getattr(q, attr)
        if value is not None:
            conds.append(sql.SQL("{} = %s").format(sql.Identifier(column)))
            params.append(value)
    if q.name_contains is not None:
        conds.append(sql.SQL("name ILIKE %s"))
        params.append(f"%{escape_like(q.name_contains)}%")
    if q.min_http_status is not None:
        conds.append(sql.SQL("http_status_code >= %s"))
        params.append(q.min_http_status)
    if q.min_duration_ns is not None:
        conds.append(sql.SQL("duration_ns >= %s"))
        params.append(q.min_duration_ns)
    for key, candidates in q.attributes:
        alts = [sql.SQL("attributes @> %s")] * len(candidates)
        conds.append(sql.SQL("(") + sql.SQL(" OR ").join(alts) + sql.SQL(")"))
        params += [Jsonb({key: c}) for c in candidates]
    _time_range(conds, params, "start_ns", q.since_ns, q.until_ns)
    return conds, params


def search_spans(conn: Conn, q: SpanQuery) -> Page[SpanSummary]:
    """Spans matching every given filter, by start time (newest first by default)."""
    conds, params = _span_conds(q)
    direction = sql.SQL("DESC" if q.order == "desc" else "ASC")
    if q.cursor is not None:
        start, trace_id, span_id = decode_cursor(q.cursor, (int, str, str))
        cmp = sql.SQL("<" if q.order == "desc" else ">")
        conds.append(sql.SQL("(start_ns, trace_id, span_id) {} (%s, %s, %s)").format(cmp))
        params += [start, trace_id, span_id]
    query = sql.SQL(
        "SELECT {cols} FROM spans {where} ORDER BY start_ns {d}, trace_id {d}, span_id {d} LIMIT %s"
    ).format(cols=_cols(_SUMMARY_COLUMNS), where=_where(conds), d=direction)
    rows = _rows(conn, query, [*params, q.limit + 1])
    items = [SpanSummary(**_summary_fields(r)) for r in rows]
    return _page(items, q.limit, lambda s: (s.start_ns, s.trace_id, s.span_id))


# --- logs ---------------------------------------------------------------------


@dataclass(frozen=True)
class LogQuery:
    trace_id: str
    span_id: str | None = None
    min_severity: int | None = None  # OTel severity_number; 17 = ERROR
    limit: int = 100
    cursor: str | None = None


def get_logs(conn: Conn, q: LogQuery) -> Page[LogEntry]:
    """Logs correlated with a trace (optionally one span), oldest first.

    Logs carry no FK to spans, so logs of a trace whose spans never arrived are
    still returned. Ordered by time_ns, falling back to observed_time_ns.
    """
    conds: list[sql.Composable] = [sql.SQL("trace_id = %s")]
    params: list[Any] = [q.trace_id]
    if q.span_id is not None:
        conds.append(sql.SQL("span_id = %s"))
        params.append(q.span_id)
    if q.min_severity is not None:
        conds.append(sql.SQL("severity_number >= %s"))
        params.append(q.min_severity)
    if q.cursor is not None:
        sort_ns, log_id = decode_cursor(q.cursor, (int, int))
        conds.append(sql.SQL("(COALESCE(time_ns, observed_time_ns, 0), id) > (%s, %s)"))
        params += [sort_ns, log_id]
    query = sql.SQL("SELECT {cols} FROM logs {where} ORDER BY sort_ns, id LIMIT %s").format(
        cols=_LOG_COLUMNS, where=_where(conds)
    )
    rows = _rows(conn, query, [*params, q.limit + 1])
    page = _page(rows, q.limit, lambda r: (r["sort_ns"], r["id"]))
    return Page(items=[_log(r) for r in page.items], next_cursor=page.next_cursor)
