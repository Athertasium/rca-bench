import os
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from rca_mock_llm import main as main_mod
from rca_mock_llm.main import MockSettings

_VARS = (
    "MOCK_LLM_HOST",
    "MOCK_LLM_PORT",
    "MOCK_LLM_CONFIG",
    "MOCK_LLM_REQUIRE_AUTH",
    "MOCK_LLM_EMBED_DIM",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults() -> None:
    assert MockSettings.from_env() == MockSettings()


def test_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, example_path: Path) -> None:
    monkeypatch.setenv("MOCK_LLM_PORT", "9000")
    monkeypatch.setenv("MOCK_LLM_CONFIG", os.pathsep.join([str(example_path), str(tmp_path), ""]))
    monkeypatch.setenv("MOCK_LLM_REQUIRE_AUTH", "off")
    monkeypatch.setenv("MOCK_LLM_EMBED_DIM", "64")
    s = MockSettings.from_env()
    assert (s.port, s.require_auth, s.embed_dim) == (9000, False, 64)
    assert s.config_paths == (example_path, tmp_path)


@pytest.mark.parametrize(
    ("var", "value"), [("MOCK_LLM_PORT", "x"), ("MOCK_LLM_REQUIRE_AUTH", "maybe")]
)
def test_bad_env(monkeypatch: pytest.MonkeyPatch, var: str, value: str) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(SystemExit, match=var):
        MockSettings.from_env()


def test_main_loads_config_and_serves(monkeypatch: pytest.MonkeyPatch, example_path: Path) -> None:
    seen: dict[str, Any] = {}

    def fake_run(app: Any, **kw: Any) -> None:
        seen.update(kw, app=app)

    monkeypatch.setenv("MOCK_LLM_CONFIG", str(example_path))
    monkeypatch.setattr(uvicorn, "run", fake_run)
    main_mod.main()
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8090)
    assert seen["app"].title == "rca mock-llm"
