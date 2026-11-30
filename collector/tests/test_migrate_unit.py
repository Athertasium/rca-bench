"""Migration discovery/validation — no database needed."""

from pathlib import Path

import pytest

from rca_collector.db.migrate import (
    Migration,
    MigrationError,
    bundled_migrations,
    discover,
    main,
)


def _write(d: Path, name: str, sql: str = "SELECT 1;") -> None:
    (d / name).write_text(sql, encoding="utf-8")


def test_discover_orders_by_version(tmp_path: Path) -> None:
    _write(tmp_path, "002_second.sql")
    _write(tmp_path, "001_first.sql")
    _write(tmp_path, "README.md", "ignored")
    ms = discover(tmp_path)
    assert [(m.version, m.name) for m in ms] == [(1, "first"), (2, "second")]


@pytest.mark.parametrize("bad", ["1_x.sql", "001-x.sql", "001_.sql", "abc_x.sql", "001_X Y.sql"])
def test_discover_rejects_bad_names(tmp_path: Path, bad: str) -> None:
    _write(tmp_path, bad)
    with pytest.raises(MigrationError, match="invalid migration filename"):
        discover(tmp_path)


def test_discover_rejects_duplicate_versions(tmp_path: Path) -> None:
    _write(tmp_path, "001_a.sql")
    _write(tmp_path, "001_b.sql")
    with pytest.raises(MigrationError, match="duplicate"):
        discover(tmp_path)


def test_discover_rejects_gaps(tmp_path: Path) -> None:
    _write(tmp_path, "001_a.sql")
    _write(tmp_path, "003_c.sql")
    with pytest.raises(MigrationError, match="contiguous"):
        discover(tmp_path)


def test_discover_rejects_empty_sql(tmp_path: Path) -> None:
    _write(tmp_path, "001_a.sql", "   \n")
    with pytest.raises(MigrationError, match="empty"):
        discover(tmp_path)


def test_checksum_stable_and_content_sensitive() -> None:
    a = Migration(1, "init", "SELECT 1;")
    assert a.checksum == Migration(1, "init", "SELECT 1;").checksum
    assert a.checksum != Migration(1, "init", "SELECT 2;").checksum
    assert len(a.checksum) == 64


def test_checksum_ignores_line_endings() -> None:
    assert Migration(1, "x", "A;\nB;\n").checksum == Migration(1, "x", "A;\r\nB;\r\n").checksum


def test_bundled_migrations_start_at_one() -> None:
    ms = bundled_migrations()
    assert ms[0].version == 1
    assert ms[0].name == "init"
    assert "CREATE TABLE spans" in ms[0].sql


def test_main_without_dsn_returns_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert main([]) == 2
