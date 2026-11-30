"""Toolchain smoke test: proves pytest, ruff and mypy are wired up."""

import sys


def test_python_version() -> None:
    assert sys.version_info >= (3, 12)
