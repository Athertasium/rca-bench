from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from rca_tool_agent import calculator, kb
from rca_tool_agent.config import DEFAULT_KB, ConfigError, Settings
from rca_tool_agent.db import jsonable
from rca_tool_agent.llm import MAX_CONTENT_CHARS, _server_attributes, messages_json

# --- calculator ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1299.00 * 1.08", 1402.92),
        ("240 * 0.175", 42.0),
        ("-(2 + 3) ** 2", -25.0),
        ("7 // 2 + 7 % 2", 4.0),
        ("  +1 / 4 ", 0.25),
    ],
)
def test_calculator_evaluates(expression: str, expected: float) -> None:
    assert calculator.evaluate(expression) == expected


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("", "empty"),
        ("1 / 0", "division by zero"),
        ("2 ** 1000", "too large"),
        ("10.0 ** 99 * 10.0 ** 99 * 10.0 ** 99 * 10.0 ** 99", "finite"),
        ("(-8) ** 0.5", "real number"),
        ("__import__('os')", "unsupported"),
        ("x + 1", "unsupported"),
        ("True + 1", "booleans"),
        ("'a' * 3", "unsupported"),
        ("1 +", "not an arithmetic expression"),
        ("1+" * 150 + "1", "longer than"),
        ("9007199254740993 + 0", "exact arithmetic"),
        ("2 ** 60", "exact arithmetic"),
        ("1\x00", "not an arithmetic expression"),
    ],
)
def test_calculator_rejects(expression: str, message: str) -> None:
    with pytest.raises(calculator.CalculatorError, match=message):
        calculator.evaluate(expression)


# --- knowledge base --------------------------------------------------------------------


def test_kb_sections_and_ranking() -> None:
    sections = kb.load_sections(DEFAULT_KB)
    assert [s.section_id for s in sections][:2] == ["returns#0", "returns#1"]
    assert len(sections) == 6 and all(s.text and s.title for s in sections)
    hits = kb.search(sections, "return policy days", top_k=2)
    assert hits[0].section.section_id == "returns#0" and hits[0].score == 2
    assert kb.search(sections, "the of and", top_k=2) == []  # only stopwords
    assert kb.search(sections, "zeppelin", top_k=2) == []


def test_kb_ties_broken_by_id(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("## One\nalpha\n## Two\nalpha\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("intro ignored alpha\n## Only\nalpha beta\n", encoding="utf-8")
    sections = kb.load_sections(tmp_path)
    assert [s.section_id for s in sections] == ["a#0", "b#0", "b#1"]
    hits = kb.search(sections, "alpha", top_k=5)
    assert [h.section.section_id for h in hits] == ["a#0", "b#0", "b#1"]


def test_kb_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        kb.load_sections(tmp_path / "nope")


# --- config ----------------------------------------------------------------------------

_ENV = (
    "TOOL_AGENT_DATABASE_URL",
    "DATABASE_URL",
    "MOCK_LLM_URL",
    "TOOL_AGENT_FX_URL",
    "TOOL_AGENT_MAX_STEPS",
    "TOOL_AGENT_TEMPERATURE",
    "TOOL_AGENT_CAPTURE_CONTENT",
)


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://x/y")
    monkeypatch.setenv("MOCK_LLM_URL", "http://mock:9000/")
    monkeypatch.setenv("TOOL_AGENT_MAX_STEPS", "3")
    monkeypatch.setenv("TOOL_AGENT_CAPTURE_CONTENT", "off")
    s = Settings.from_env()
    assert s.database_url == "postgresql://x/y"
    assert s.llm_base_url == "http://mock:9000/v1"
    assert s.fx_url == "http://mock:9000/stub/fx-rates"
    assert s.max_steps == 3 and s.capture_content is False and s.kb_dir == DEFAULT_KB


def test_settings_without_database_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV:
        monkeypatch.delenv(var, raising=False)
    assert Settings.from_env().database_url == ""


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("TOOL_AGENT_MAX_STEPS", "0"),
        ("TOOL_AGENT_MAX_STEPS", "two"),
        ("TOOL_AGENT_TEMPERATURE", "nan"),
        ("TOOL_AGENT_TEMPERATURE", "warm"),
        ("TOOL_AGENT_CAPTURE_CONTENT", "maybe"),
    ],
)
def test_settings_reject_bad_values(monkeypatch: pytest.MonkeyPatch, var: str, value: str) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ConfigError, match=var):
        Settings.from_env()


# --- helpers ---------------------------------------------------------------------------


def test_jsonable_converts_db_types() -> None:
    row = {"total_eur": Decimal("1299.00"), "ordered_on": date(2026, 11, 2), "x": None}
    assert jsonable(row) == {"total_eur": 1299.0, "ordered_on": "2026-11-02", "x": None}


def test_messages_json_caps_content() -> None:
    long = "y" * (MAX_CONTENT_CHARS + 10)
    payload = messages_json([HumanMessage(long), AIMessage("ok")])
    assert '"role": "user"' in payload and "…" in payload and len(payload) < len(long) + 100


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://mock/v1", {"server.address": "mock", "server.port": 80}),
        (
            "https://api.example.com:8443/v1",
            {"server.address": "api.example.com", "server.port": 8443},
        ),
    ],
)
def test_server_attributes(url: str, expected: dict[str, object]) -> None:
    assert _server_attributes(url) == expected


def test_server_attributes_rejects_bad_url() -> None:
    with pytest.raises(ConfigError):
        _server_attributes("mock:8090")


def test_redact_drops_credentials() -> None:
    from rca_tool_agent.http_api import redact

    url = "https://user:pw@fx.example.com:8443/v1/rates?api_key=k#frag"
    assert redact(url) == "https://fx.example.com:8443/v1/rates"
    assert redact("http://fx.example.com/rates") == "http://fx.example.com/rates"
