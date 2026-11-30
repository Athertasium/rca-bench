"""Chunk storage and similarity search in Postgres + pgvector (schema ``rag_qa``)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from rca_rag_qa.chunking import Chunk
from rca_rag_qa.telemetry import code_attributes, tracer

SCHEMA = "rag_qa"
TABLE = sql.SQL("{}.chunks").format(sql.Identifier(SCHEMA))
TABLE_NAME = f"{SCHEMA}.chunks"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    score: float  # cosine similarity, 1 = identical direction


def _vector(values: Sequence[float]) -> str:
    """pgvector text literal: ``[0.1,0.2,...]``."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def _without_none(attrs: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in attrs.items() if v is not None}


def _record_db_error(span: Span, err: BaseException) -> None:
    sqlstate = getattr(err, "sqlstate", None)
    if sqlstate:
        span.set_attribute("db.response.status_code", sqlstate)
    span.set_attribute("error.type", sqlstate or type(err).__qualname__)
    span.record_exception(err, escaped=True)
    span.set_status(Status(StatusCode.ERROR, f"{type(err).__name__}: {err}"[:500]))


@contextmanager
def _db_span(summary: str, attributes: Mapping[str, Any]) -> Iterator[Span]:
    with tracer.start_as_current_span(
        summary,
        kind=SpanKind.CLIENT,
        attributes=_without_none(attributes),
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as err:
            _record_db_error(span, err)
            raise


def connect(dsn: str, timeout_s: int = 5) -> psycopg.Connection[Any]:
    """An autocommit connection, traced (a bad DSN or a down server shows as a db span)."""
    info = conninfo_to_dict(dsn)
    attributes = {
        "db.system.name": "postgresql",
        "db.namespace": info.get("dbname"),
        "db.operation.name": "connect",
        "server.address": info.get("host"),
        "server.port": int(str(info["port"])) if info.get("port") else None,
        **code_attributes(connect),
    }
    with _db_span("connect postgresql", attributes):
        return psycopg.connect(dsn, autocommit=True, connect_timeout=timeout_s)


class VectorStore:
    def __init__(self, conn: psycopg.Connection[Any], dim: int) -> None:
        self.conn = conn
        self.dim = dim

    def _span(self, operation: str, caller: Any) -> Any:
        info = self.conn.info
        return _db_span(
            f"{operation} {TABLE_NAME}",
            {
                "db.system.name": "postgresql",
                "db.namespace": info.dbname,
                "db.operation.name": operation,
                "db.query.summary": f"{operation} {TABLE_NAME}",
                "server.address": info.host or None,
                "server.port": info.port or None,
                **code_attributes(caller),
            },
        )

    def ensure_schema(self) -> None:
        """Create the extension, schema and table; refuse a dimension mismatch."""
        with self._span("CREATE", self.ensure_schema):
            with self.conn.transaction():
                self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                self.conn.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(SCHEMA))
                )
                self.conn.execute(
                    sql.SQL(
                        """
                        CREATE TABLE IF NOT EXISTS {} (
                            chunk_id  TEXT PRIMARY KEY,
                            doc_id    TEXT NOT NULL,
                            ordinal   INT  NOT NULL,
                            text      TEXT NOT NULL,
                            sha256    TEXT NOT NULL,
                            embedding vector({}) NOT NULL
                        )
                        """
                    ).format(TABLE, sql.Literal(self.dim))
                )
            row = self.conn.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                WHERE a.attrelid = %s::regclass AND a.attname = 'embedding'
                """,
                (TABLE_NAME,),
            ).fetchone()
        if row is None or row[0] != f"vector({self.dim})":
            found = row[0] if row else "missing"
            raise RuntimeError(
                f"{TABLE_NAME}.embedding is {found}, expected vector({self.dim}); "
                "drop the table or set RAG_EMBED_DIM to match"
            )

    def replace_document(
        self, doc_id: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        """Atomically swap a document's chunks (re-ingest is idempotent)."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        with self._span("INSERT", self.replace_document) as span, self.conn.transaction():
            span.set_attribute("rag.doc_id", doc_id)
            span.set_attribute("db.operation.batch.size", len(chunks))
            self.conn.execute(sql.SQL("DELETE FROM {} WHERE doc_id = %s").format(TABLE), (doc_id,))
            with self.conn.cursor() as cur:
                cur.executemany(
                    sql.SQL(
                        """
                        INSERT INTO {} (chunk_id, doc_id, ordinal, text, sha256, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s::vector)
                        """
                    ).format(TABLE),
                    [
                        (c.chunk_id, c.doc_id, c.ordinal, c.text, c.sha256, _vector(v))
                        for c, v in zip(chunks, vectors, strict=True)
                    ],
                )

    def delete_other_documents(self, keep_doc_ids: Sequence[str]) -> int:
        """Remove chunks of documents no longer in the corpus; returns rows deleted."""
        with self._span("DELETE", self.delete_other_documents) as span:
            cur = self.conn.execute(
                sql.SQL("DELETE FROM {} WHERE doc_id <> ALL(%s)").format(TABLE),
                (list(keep_doc_ids),),
            )
            span.set_attribute("rag.deleted_chunks", cur.rowcount)
            return cur.rowcount

    def search(self, query_vector: Sequence[float], limit: int) -> list[RetrievedChunk]:
        """The ``limit`` nearest chunks by cosine distance, best first."""
        literal = _vector(query_vector)
        with self._span("SELECT", self.search) as span:
            rows = self.conn.execute(
                sql.SQL(
                    """
                    SELECT chunk_id, doc_id, text, 1 - (embedding <=> %s::vector) AS score
                    FROM {}
                    ORDER BY embedding <=> %s::vector, chunk_id
                    LIMIT %s
                    """
                ).format(TABLE),
                (literal, literal, limit),
            ).fetchall()
            span.set_attribute("db.response.returned_rows", len(rows))
        return [RetrievedChunk(r[0], r[1], r[2], float(r[3])) for r in rows]

    def count(self) -> int:
        row = self.conn.execute(sql.SQL("SELECT count(*) FROM {}").format(TABLE)).fetchone()
        return int(row[0]) if row else 0
