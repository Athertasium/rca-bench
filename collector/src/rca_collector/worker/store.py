"""Write a Batch to Postgres in ONE transaction, idempotently.

Lock ordering (avoids deadlocks between concurrent workers): trace rows are
created and then locked in trace_id order before any span is inserted; spans,
events and logs are inserted in key order.

Trace summaries are *recomputed* from `spans` for every touched trace, so
redelivered or out-of-order spans (children before the root) never skew
span_count / error_count / root / start / end.

psycopg 3 `executemany` runs in pipeline mode, which is fast enough at
benchmark scale; switch to COPY + temp table if batches grow large.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from rca_collector.normalize import SpanFacts
from rca_collector.worker.rows import Batch, SpanRow

Conn = psycopg.Connection[Any]

_INSERT_TRACES = """
INSERT INTO traces (trace_id)
SELECT t FROM unnest(%s::text[]) AS t ORDER BY t
ON CONFLICT (trace_id) DO NOTHING
"""

_LOCK_TRACES = "SELECT trace_id FROM traces WHERE trace_id = ANY(%s) ORDER BY trace_id FOR UPDATE"

_BASE_SPAN_COLUMNS = (
    "trace_id", "span_id", "parent_span_id", "name", "kind", "status_code", "status_message",
    "start_ns", "end_ns", "service_name", "scope_name", "scope_version", "trace_state",
    "attributes", "resource_attributes", "links",
    "dropped_attributes_count", "dropped_events_count", "dropped_links_count",
)  # fmt: skip
# Typed fact columns (migration 002) are generated from SpanFacts so the two never drift.
_FACT_COLUMNS = tuple(f.name for f in fields(SpanFacts))
_SPAN_COLUMNS = _BASE_SPAN_COLUMNS + _FACT_COLUMNS

_INSERT_SPAN = f"""
INSERT INTO spans ({", ".join(_SPAN_COLUMNS)})
VALUES ({", ".join(f"%({c})s" for c in _SPAN_COLUMNS)})
ON CONFLICT (trace_id, span_id) DO NOTHING
RETURNING 1
"""  # noqa: S608 - column names are code constants, values are parameters

_INSERT_EVENT = """
INSERT INTO span_events (
    trace_id, span_id, event_index, name, time_ns, attributes, dropped_attributes_count
) VALUES (
    %(trace_id)s, %(span_id)s, %(event_index)s, %(name)s, %(time_ns)s, %(attributes)s,
    %(dropped_attributes_count)s
)
ON CONFLICT (trace_id, span_id, event_index) DO NOTHING
RETURNING 1
"""

_INSERT_LOG = """
INSERT INTO logs (
    dedup_key, time_ns, observed_time_ns, severity_number, severity_text, body,
    trace_id, span_id, service_name, scope_name, attributes, resource_attributes,
    dropped_attributes_count, flags
) VALUES (
    %(dedup_key)s, %(time_ns)s, %(observed_time_ns)s, %(severity_number)s, %(severity_text)s,
    %(body)s, %(trace_id)s, %(span_id)s, %(service_name)s, %(scope_name)s, %(attributes)s,
    %(resource_attributes)s, %(dropped_attributes_count)s, %(flags)s
)
ON CONFLICT (dedup_key) DO NOTHING
RETURNING 1
"""

# Root = earliest parentless span; if the root has not arrived yet, fall back to the
# earliest span for service_name only and leave root_span_* NULL.
_RECOMPUTE_SUMMARIES = """
WITH agg AS (
    SELECT trace_id,
           count(*)                                     AS span_count,
           count(*) FILTER (WHERE status_code = 'error') AS error_count,
           min(start_ns)                                AS start_ns,
           max(end_ns)                                  AS end_ns
    FROM spans WHERE trace_id = ANY(%(ids)s) GROUP BY trace_id
), root AS (
    SELECT DISTINCT ON (trace_id)
           trace_id, span_id, name, service_name, parent_span_id IS NULL AS is_root
    FROM spans WHERE trace_id = ANY(%(ids)s)
    ORDER BY trace_id, (parent_span_id IS NOT NULL), start_ns, span_id
)
UPDATE traces t SET
    span_count       = agg.span_count,
    error_count      = agg.error_count,
    start_ns         = agg.start_ns,
    end_ns           = agg.end_ns,
    root_span_id     = CASE WHEN root.is_root THEN root.span_id END,
    root_span_name   = CASE WHEN root.is_root THEN root.name END,
    service_name     = root.service_name,
    last_ingested_at = now()
FROM agg JOIN root USING (trace_id)
WHERE t.trace_id = agg.trace_id
"""


@dataclass(frozen=True)
class WriteResult:
    """Rows newly inserted (duplicates from redelivery are not counted)."""

    spans: int = 0
    events: int = 0
    logs: int = 0
    traces_touched: int = 0


def _jsonb(row: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: Jsonb(v) if k in keys else v for k, v in row.items()}


def _span_params(s: SpanRow) -> dict[str, Any]:
    base = {k: v for k, v in vars(s).items() if k != "facts"}
    facts = {
        k: list(v) if isinstance(v, tuple) else v  # TEXT[] wants a list
        for k, v in vars(s.facts).items()
    }
    return _jsonb(base, "attributes", "resource_attributes", "links") | facts


def _insert_many(conn: Conn, sql: str, params: list[dict[str, Any]]) -> int:
    if not params:
        return 0
    inserted = 0
    with conn.cursor() as cur:
        cur.executemany(sql, params, returning=True)
        while True:
            inserted += len(cur.fetchall())
            if not cur.nextset():
                break
    return inserted


def write_batch(conn: Conn, batch: Batch) -> WriteResult:
    if not conn.autocommit:
        raise ValueError(
            "write_batch() needs an autocommit connection (it manages the transaction)"
        )
    if batch.is_empty:
        return WriteResult()
    trace_ids = list(batch.trace_ids)
    spans = sorted(batch.spans, key=lambda s: (s.trace_id, s.span_id))
    events = sorted(batch.events, key=lambda e: (e.trace_id, e.span_id, e.event_index))
    logs = sorted(batch.logs, key=lambda r: r.dedup_key)
    with conn.transaction():
        if trace_ids:
            conn.execute(_INSERT_TRACES, (trace_ids,))
            conn.execute(_LOCK_TRACES, (trace_ids,))
        n_spans = _insert_many(
            conn,
            _INSERT_SPAN,
            [_span_params(s) for s in spans],
        )
        n_events = _insert_many(
            conn, _INSERT_EVENT, [_jsonb(vars(e), "attributes") for e in events]
        )
        if trace_ids:
            conn.execute(_RECOMPUTE_SUMMARIES, {"ids": trace_ids})
        n_logs = _insert_many(
            conn,
            _INSERT_LOG,
            [_jsonb(vars(r), "body", "attributes", "resource_attributes") for r in logs],
        )
    return WriteResult(n_spans, n_events, n_logs, len(trace_ids))
