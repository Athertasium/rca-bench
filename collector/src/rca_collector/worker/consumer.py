"""Redis stream consumer (consumer group) that writes batches to Postgres.

Delivery guarantees:
- entries are XACK'd and XDEL'd only AFTER the DB transaction commits
  (at-least-once; the store is idempotent so redelivery is harmless)
- entries left pending by a crashed worker are reclaimed with XAUTOCLAIM
- entries that can never be stored go to the dead-letter stream `<stream>:dead`
  (replayable: it keeps the original fields + error) and are then acked:
    * undecodable payloads (or a decoder bug),
    * entries Postgres rejects with a *data* error (SQLSTATE class 22/23/54),
    * reclaimed entries delivered more than `max_deliveries` times (any poison)
- every other error (connection loss, missing table, permissions, ...) propagates:
  entries stay pending and are retried, never dead-lettered
- XDEL after ack assumes this is the stream's only consumer group
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

import psycopg
import redis

from rca_collector.worker.rows import BadPayloadError, Batch, rows_from_entry
from rca_collector.worker.store import WriteResult, write_batch

log = logging.getLogger(__name__)

Entry = tuple[bytes, dict[bytes, bytes]]
# SQLSTATE classes meaning "this data can never be stored": 22 data exception,
# 23 integrity violation, 54 program limit exceeded (e.g. index row too large).
_DATA_SQLSTATE_CLASSES = frozenset({"22", "23", "54"})
_DEAD_MAXLEN = 10_000
_ERROR_LIMIT = 500


def is_data_error(err: BaseException) -> bool:
    sqlstate = getattr(err, "sqlstate", None)
    return (
        isinstance(err, psycopg.Error)
        and isinstance(sqlstate, str)
        and sqlstate[:2] in _DATA_SQLSTATE_CLASSES
    )


@dataclass(frozen=True)
class ConsumerConfig:
    stream: str
    consumer: str
    group: str = "rca-workers"
    batch_size: int = 50
    block_ms: int = 2_000
    claim_idle_ms: int = 60_000
    # A reclaimed entry delivered more often than this is poison (it keeps crashing
    # or failing); dead-letter it. Reclaims only run while the DB is connected, so a
    # DB outage does not burn deliveries.
    max_deliveries: int = 10

    @property
    def dead_stream(self) -> str:
        return f"{self.stream}:dead"


@dataclass(frozen=True)
class RunResult:
    entries: int = 0
    spans: int = 0
    events: int = 0
    logs: int = 0
    dead_lettered: int = 0

    def add(self, w: WriteResult) -> RunResult:
        return RunResult(
            self.entries,
            self.spans + w.spans,
            self.events + w.events,
            self.logs + w.logs,
            self.dead_lettered,
        )


class StreamConsumer:
    def __init__(
        self, rds: redis.Redis, conn: psycopg.Connection[Any], config: ConsumerConfig
    ) -> None:
        self.rds = rds
        self.conn = conn
        self.config = config
        self._claim_cursor: bytes | str = "0-0"

    def ensure_group(self) -> None:
        try:
            self.rds.xgroup_create(self.config.stream, self.config.group, id="0", mkstream=True)
        except redis.ResponseError as err:
            if "BUSYGROUP" not in str(err):
                raise

    # --- reading ------------------------------------------------------------

    def _claim_stale(self) -> list[Entry]:
        cfg = self.config
        resp = self.rds.xautoclaim(
            cfg.stream,
            cfg.group,
            cfg.consumer,
            min_idle_time=cfg.claim_idle_ms,
            start_id=self._claim_cursor,
            count=cfg.batch_size,
        )
        self._claim_cursor = cast(bytes, resp[0])  # back to "0-0" once the scan wraps
        claimed = cast(list[tuple[bytes, dict[bytes, bytes] | None]], resp[1])
        ghosts = [eid for eid, fields in claimed if not fields]  # deleted (Redis 6.2)
        if ghosts:
            self.rds.xack(cfg.stream, cfg.group, *ghosts)
        return [(eid, fields) for eid, fields in claimed if fields]

    def _deliveries(self, entry_id: bytes) -> int:
        info = self.rds.xpending_range(
            self.config.stream, self.config.group, min=entry_id, max=entry_id, count=1
        )
        return int(info[0]["times_delivered"]) if info else 0

    def _drop_poison(self, entries: list[Entry]) -> tuple[list[Entry], int]:
        keep: list[Entry] = []
        dead = 0
        for entry_id, fields in entries:
            delivered = self._deliveries(entry_id)
            if delivered > self.config.max_deliveries:
                self._dead_letter(entry_id, fields, f"poison: delivered {delivered} times")
                dead += 1
            else:
                keep.append((entry_id, fields))
        return keep, dead

    def _read_new(self) -> list[Entry]:
        cfg = self.config
        resp = self.rds.xreadgroup(
            cfg.group, cfg.consumer, {cfg.stream: ">"}, count=cfg.batch_size, block=cfg.block_ms
        )
        if not resp:
            return []
        entries = cast(list[Entry], resp[0][1])  # type: ignore[index]
        return entries

    # --- acking -------------------------------------------------------------

    def _done(self, ids: list[bytes]) -> None:
        if not ids:
            return
        pipe = self.rds.pipeline(transaction=True)
        pipe.xack(self.config.stream, self.config.group, *ids)
        pipe.xdel(self.config.stream, *ids)
        pipe.execute()

    def _dead_letter(self, entry_id: bytes, fields: dict[bytes, bytes], reason: str) -> None:
        log.error("dead-lettering entry %s: %.*s", entry_id.decode(), _ERROR_LIMIT, reason)
        record: dict[Any, Any] = {
            **fields,
            b"error": reason[:_ERROR_LIMIT],
            b"source_id": entry_id,
        }
        self.rds.xadd(self.config.dead_stream, record, maxlen=_DEAD_MAXLEN, approximate=True)
        self._done([entry_id])

    # --- processing ---------------------------------------------------------

    def _decode(self, entries: list[Entry]) -> tuple[list[tuple[bytes, Batch]], int]:
        good: list[tuple[bytes, Batch]] = []
        dead = 0
        for entry_id, fields in entries:
            kind, payload = fields.get(b"kind", b""), fields.get(b"payload", b"")
            try:
                good.append((entry_id, rows_from_entry(kind, payload, source=entry_id.decode())))
            except BadPayloadError as err:
                self._dead_letter(entry_id, fields, str(err))
                dead += 1
            except Exception as err:  # decoder bug: park the entry, keep the worker alive
                log.exception("decoder crashed on entry %s", entry_id.decode())
                reason = f"decoder crashed: {type(err).__name__}: {err}"
                self._dead_letter(entry_id, fields, reason)
                dead += 1
        return good, dead

    def _write_one_by_one(
        self, good: list[tuple[bytes, Batch]], fields_by_id: dict[bytes, dict[bytes, bytes]]
    ) -> tuple[RunResult, int]:
        """Fallback after a data error: isolate the poison entries."""
        result, dead = RunResult(), 0
        for entry_id, batch in good:
            try:
                result = result.add(write_batch(self.conn, batch))
                self._done([entry_id])
            except psycopg.Error as err:
                if not is_data_error(err):
                    raise
                self._dead_letter(entry_id, fields_by_id[entry_id], f"db rejected entry: {err}")
                dead += 1
        return result, dead

    def process(self, entries: list[Entry]) -> RunResult:
        if not entries:
            return RunResult()
        good, dead = self._decode(entries)
        result = RunResult()
        if good:
            merged = Batch()
            for _, batch in good:
                merged = merged.merge(batch)
            try:
                result = result.add(write_batch(self.conn, merged))
                self._done([eid for eid, _ in good])
            except psycopg.Error as err:
                if not is_data_error(err):
                    raise  # transient/config problem: leave entries pending
                log.warning("batch rejected (%s); retrying entries individually", err)
                fields_by_id = dict(entries)
                result, more_dead = self._write_one_by_one(good, fields_by_id)
                dead += more_dead
        return RunResult(len(entries), result.spans, result.events, result.logs, dead)

    def run_once(self) -> RunResult:
        """Reclaim stale entries first, otherwise read new ones; process one batch."""
        stale = self._claim_stale()
        if not stale:
            return self.process(self._read_new())
        entries, dead = self._drop_poison(stale)
        result = self.process(entries)
        return RunResult(
            result.entries + dead,
            result.spans,
            result.events,
            result.logs,
            result.dead_lettered + dead,
        )
