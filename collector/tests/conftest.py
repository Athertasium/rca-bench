"""Integration fixtures: a throwaway Postgres database per test."""

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

ADMIN_DSN = os.environ.get("DATABASE_URL", "postgresql://rca:rca@localhost:5432/rca")


@pytest.fixture
def temp_db_dsn() -> Iterator[str]:
    name = f"rca_test_{uuid.uuid4().hex[:10]}"
    try:
        admin = psycopg.connect(ADMIN_DSN, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as err:  # pragma: no cover - env dependent
        pytest.skip(f"Postgres not reachable ({err}); run `docker compose up -d`")
    with admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        params = conninfo_to_dict(ADMIN_DSN)
        params["dbname"] = name
        try:
            yield make_conninfo(**params)  # type: ignore[arg-type]
        finally:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


@pytest.fixture
def conn(temp_db_dsn: str) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with psycopg.connect(temp_db_dsn, autocommit=True) as c:
        yield c


@pytest.fixture
def migrated_dsn(temp_db_dsn: str) -> str:
    from rca_collector.db.migrate import migrate

    with psycopg.connect(temp_db_dsn, autocommit=True) as c:
        migrate(c)
    return temp_db_dsn


REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")


@pytest.fixture
def stream_name() -> Iterator[str]:
    """A unique Redis stream (+ its dead-letter stream), deleted afterwards."""
    import redis

    name = f"rca:test:{uuid.uuid4().hex[:8]}"
    client = redis.Redis.from_url(REDIS_URL)
    try:
        client.ping()
    except redis.RedisError as err:  # pragma: no cover - env dependent
        pytest.skip(f"Redis not reachable ({err}); run `docker compose up -d`")
    try:
        yield name
    finally:
        client.delete(name, f"{name}:dead")
        client.close()
