"""Minimal forward-only SQL migration runner.

Migrations are files named ``NNN_snake_name.sql`` in ``rca_collector/db/migrations``,
numbered contiguously from 001. Each runs in its own transaction and is recorded in
``schema_migrations`` with a SHA-256 checksum; editing an applied migration is an
error (add a new one instead). A Postgres advisory lock serialises concurrent runs.

Usage:  uv run rca-migrate [--dsn postgresql://...]   (defaults to $DATABASE_URL)
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import psycopg

log = logging.getLogger(__name__)

_FILENAME = re.compile(r"^(?P<version>\d{3})_(?P<name>[a-z0-9]+(?:_[a-z0-9]+)*)\.sql$")
_LOCK_KEY = 0x5243_4142  # "RCAB"

Conn = psycopg.Connection[Any]

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    name       TEXT        NOT NULL,
    checksum   CHAR(64)    NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


class MigrationError(Exception):
    """Invalid migration set or database state."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        normalized = self.sql.replace("\r\n", "\n").encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()


def discover(directory: Path | Traversable) -> tuple[Migration, ...]:
    found: dict[int, Migration] = {}
    for entry in directory.iterdir():
        if not entry.name.endswith(".sql"):
            continue
        match = _FILENAME.match(entry.name)
        if match is None:
            raise MigrationError(f"invalid migration filename: {entry.name!r}")
        version = int(match["version"])
        if version in found:
            raise MigrationError(f"duplicate migration version {version:03d}")
        sql = entry.read_text(encoding="utf-8")
        if not sql.strip():
            raise MigrationError(f"migration {entry.name} is empty")
        found[version] = Migration(version, match["name"], sql)
    ordered = tuple(found[v] for v in sorted(found))
    if [m.version for m in ordered] != list(range(1, len(ordered) + 1)):
        raise MigrationError("migration versions must be contiguous from 001")
    return ordered


def bundled_migrations() -> tuple[Migration, ...]:
    return discover(resources.files("rca_collector.db").joinpath("migrations"))


def applied_versions(conn: Conn) -> dict[int, str]:
    """version -> checksum of migrations recorded in the database."""
    conn.execute(_CREATE_TABLE)
    rows = conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
    return {int(v): str(c) for v, c in rows}


def _verify(applied: dict[int, str], known: Sequence[Migration]) -> None:
    by_version = {m.version: m for m in known}
    unknown = sorted(set(applied) - set(by_version))
    if unknown:
        raise MigrationError(f"database has unknown migration versions {unknown}")
    for version, checksum in applied.items():
        if by_version[version].checksum != checksum:
            raise MigrationError(
                f"checksum mismatch for applied migration {version:03d}; "
                "never edit an applied migration, add a new one"
            )


def migrate(conn: Conn, migrations: Sequence[Migration] | None = None) -> list[Migration]:
    """Apply pending migrations. Returns the ones applied by this call.

    Requires an autocommit connection: each migration then gets a real transaction
    (not a savepoint) and the session-level advisory lock spans the whole run.
    """
    if not conn.autocommit:
        raise MigrationError("migrate() needs an autocommit connection")
    known = bundled_migrations() if migrations is None else tuple(migrations)
    done: list[Migration] = []
    conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_KEY,))
    try:
        applied = applied_versions(conn)
        _verify(applied, known)
        for m in known:
            if m.version in applied:
                continue
            with conn.transaction():
                conn.execute(m.sql.encode("utf-8"))
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                    (m.version, m.name, m.checksum),
                )
            log.info("applied migration %03d_%s", m.version, m.name)
            done.append(m)
    finally:
        _unlock(conn)
    return done


def _unlock(conn: Conn) -> None:
    # Never mask the original error; a dead session releases the lock server-side.
    try:
        conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_KEY,))
    except psycopg.Error as err:
        log.warning("could not release migration lock: %s", err)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="rca-migrate", description=__doc__.splitlines()[0])
    parser.add_argument("--dsn", default=os.environ.get("DATABASE_URL"))
    args = parser.parse_args(argv)
    if not args.dsn:
        log.error("no database: pass --dsn or set DATABASE_URL")
        return 2
    try:
        with psycopg.connect(args.dsn, autocommit=True, connect_timeout=5) as conn:
            done = migrate(conn)
    except (MigrationError, psycopg.Error) as err:
        log.error("migration failed: %s", err)
        return 1
    log.info("database up to date (%d applied now)", len(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
