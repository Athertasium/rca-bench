"""Orders and customers in Postgres (schema ``tool_agent``): seed + traced lookups."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from decimal import Decimal
from typing import Any, Self

import psycopg
from opentelemetry.trace import Span
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from rca_tool_agent.seed import CUSTOMERS, ORDERS
from rca_tool_agent.telemetry import client_span, code_attributes

SCHEMA = "tool_agent"  # literal in the SQL below too

DDL = """
CREATE SCHEMA IF NOT EXISTS tool_agent;
CREATE TABLE IF NOT EXISTS tool_agent.customers (
    customer_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    country     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_agent.orders (
    order_id     TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES tool_agent.customers,
    product      TEXT NOT NULL,
    total_eur    NUMERIC(10, 2) NOT NULL,
    status       TEXT NOT NULL,
    ordered_on   DATE NOT NULL,
    delivered_on DATE
);
"""

UPSERT_CUSTOMER = """
INSERT INTO tool_agent.customers (customer_id, name, email, country)
VALUES (%(customer_id)s, %(name)s, %(email)s, %(country)s)
ON CONFLICT (customer_id) DO UPDATE SET
    name = EXCLUDED.name, email = EXCLUDED.email, country = EXCLUDED.country
"""

UPSERT_ORDER = """
INSERT INTO tool_agent.orders
    (order_id, customer_id, product, total_eur, status, ordered_on, delivered_on)
VALUES (%(order_id)s, %(customer_id)s, %(product)s, %(total_eur)s,
        %(status)s, %(ordered_on)s, %(delivered_on)s)
ON CONFLICT (order_id) DO UPDATE SET
    customer_id = EXCLUDED.customer_id, product = EXCLUDED.product,
    total_eur = EXCLUDED.total_eur, status = EXCLUDED.status,
    ordered_on = EXCLUDED.ordered_on, delivered_on = EXCLUDED.delivered_on
"""


class NotFoundError(LookupError):
    pass


def jsonable(row: dict[str, Any]) -> dict[str, Any]:
    """A DB row with NUMERIC -> float and DATE -> ISO string."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, Decimal):
            out[key] = float(value)
        elif isinstance(value, date):
            out[key] = value.isoformat()
        else:
            out[key] = value
    return out


def connect(dsn: str, timeout_s: int = 5) -> psycopg.Connection[Any]:
    """An autocommit connection, traced (a bad DSN or a down server shows as a db span)."""
    if not dsn:
        raise RuntimeError("no database configured (set TOOL_AGENT_DATABASE_URL)")
    attributes = {
        "db.system.name": "postgresql",
        "db.operation.name": "connect",
        **code_attributes(connect),
    }
    with client_span("connect postgresql", attributes) as span:  # a bad DSN fails in here too
        info = conninfo_to_dict(dsn)
        for key, value in (
            ("db.namespace", info.get("dbname")),
            ("server.address", info.get("host")),
            ("server.port", int(str(info["port"])) if info.get("port") else None),
        ):
            if value is not None:
                span.set_attribute(key, value)
        return psycopg.connect(dsn, autocommit=True, connect_timeout=timeout_s)


class OrderStore:
    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self.conn = conn

    @contextmanager
    def _span(self, operation: str, table: str, caller: Callable[..., Any]) -> Iterator[Span]:
        info = self.conn.info
        summary = f"{operation} {SCHEMA}.{table}"
        attributes = {
            "db.system.name": "postgresql",
            "db.namespace": info.dbname,
            "db.operation.name": operation,
            "db.collection.name": f"{SCHEMA}.{table}",
            "db.query.summary": summary,
            "server.address": info.host or None,
            "server.port": info.port or None,
            **code_attributes(caller),
        }
        with client_span(summary, attributes) as span:
            try:
                yield span
            except psycopg.Error as err:
                if err.sqlstate:  # kept as error.type by client_span
                    span.set_attribute("db.response.status_code", err.sqlstate)
                    span.set_attribute("error.type", err.sqlstate)
                raise

    def seed(self) -> tuple[int, int]:
        """Create the schema and upsert the demo rows; returns (customers, orders)."""
        with self._span("INSERT", "orders", self.seed) as span, self.conn.transaction():
            self.conn.execute(DDL)
            with self.conn.cursor() as cur:
                cur.executemany(UPSERT_CUSTOMER, CUSTOMERS)
                cur.executemany(UPSERT_ORDER, ORDERS)
            span.set_attribute("db.operation.batch.size", len(CUSTOMERS) + len(ORDERS))
        return len(CUSTOMERS), len(ORDERS)

    def _one(self, table: str, key: str, value: str, caller: Callable[..., Any]) -> dict[str, Any]:
        query = sql.SQL("SELECT * FROM {} WHERE {} = %s").format(
            sql.Identifier(SCHEMA, table), sql.Identifier(key)
        )
        with self._span("SELECT", table, caller) as span:
            with self.conn.cursor(row_factory=dict_row) as cur:
                row = cur.execute(query, (value,)).fetchone()
            span.set_attribute("db.response.returned_rows", 0 if row is None else 1)
        if row is None:
            raise NotFoundError(f"no {table.removesuffix('s')} with {key} {value!r}")
        return jsonable(row)

    def get_order(self, order_id: str) -> dict[str, Any]:
        return self._one("orders", "order_id", order_id, self.get_order)

    def get_customer(self, customer_id: str) -> dict[str, Any]:
        return self._one("customers", "customer_id", customer_id, self.get_customer)


class LazyStore:
    """Connects on first use, so questions that need no DB tool never touch Postgres."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._conn: psycopg.Connection[Any] | None = None

    def store(self) -> OrderStore:
        if self._conn is None or self._conn.closed:
            self.close()  # release a broken connection before replacing it
            self._conn = connect(self._dsn)
        return OrderStore(self._conn)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
