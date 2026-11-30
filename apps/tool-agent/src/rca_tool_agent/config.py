"""Settings from environment variables (every knob a fault might turn lives here)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]  # apps/tool-agent
DEFAULT_KB = APP_ROOT / "kb"


class ConfigError(ValueError):
    pass


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _int(name: str, default: int, minimum: int = 1) -> int:
    raw = _env(name, str(default))
    try:
        value = int(raw)
    except ValueError as err:
        raise ConfigError(f"{name}={raw!r} is not an integer") from err
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}")
    return value


def _float(name: str, default: float, minimum: float = 0.0, maximum: float = math.inf) -> float:
    """A finite number in [minimum, maximum]."""
    raw = _env(name, str(default))
    try:
        value = float(raw)
    except ValueError as err:
        raise ConfigError(f"{name}={raw!r} is not a number") from err
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ConfigError(f"{name}={raw!r} must be a finite number in [{minimum}, {maximum}]")
    return value


def _bool(name: str, default: bool) -> bool:
    raw = _env(name, "true" if default else "false").lower()
    if raw not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
        raise ConfigError(f"{name}={raw!r} is not a boolean")
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    database_url: str  # may be "" for questions that need no DB tool
    fx_url: str = "http://127.0.0.1:8090/stub/fx-rates"
    llm_base_url: str = "http://127.0.0.1:8090/v1"
    llm_api_key: str = "mock-key"
    llm_provider: str = "openai"  # gen_ai.provider.name: the API flavour spoken
    chat_model: str = "mock-model"
    temperature: float = 0.0
    max_tokens: int = 512
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_max_backoff_s: float = 10.0
    max_steps: int = 6  # model calls per question
    http_timeout_s: float = 5.0
    kb_top_k: int = 2
    capture_content: bool = True  # prompts/completions and tool args/results on spans
    kb_dir: Path = DEFAULT_KB

    @classmethod
    def from_env(cls) -> Settings:
        # 127.0.0.1, not localhost: on Windows "localhost" tries ::1 first (+2s per connection)
        mock_url = _env("MOCK_LLM_URL", "http://127.0.0.1:8090").rstrip("/")
        d = cls(database_url="")
        return cls(
            database_url=_env("TOOL_AGENT_DATABASE_URL", os.environ.get("DATABASE_URL", "")),
            fx_url=_env("TOOL_AGENT_FX_URL", f"{mock_url}/stub/fx-rates"),
            llm_base_url=_env("TOOL_AGENT_LLM_BASE_URL", f"{mock_url}/v1"),
            llm_api_key=_env("TOOL_AGENT_LLM_API_KEY", d.llm_api_key),
            llm_provider=_env("TOOL_AGENT_LLM_PROVIDER", d.llm_provider),
            chat_model=_env("TOOL_AGENT_CHAT_MODEL", d.chat_model),
            temperature=_float("TOOL_AGENT_TEMPERATURE", d.temperature, maximum=2.0),
            max_tokens=_int("TOOL_AGENT_MAX_TOKENS", d.max_tokens),
            llm_timeout_s=_float("TOOL_AGENT_LLM_TIMEOUT_S", d.llm_timeout_s, minimum=0.01),
            llm_max_retries=_int("TOOL_AGENT_LLM_MAX_RETRIES", d.llm_max_retries, minimum=0),
            llm_max_backoff_s=_float("TOOL_AGENT_LLM_MAX_BACKOFF_S", d.llm_max_backoff_s),
            max_steps=_int("TOOL_AGENT_MAX_STEPS", d.max_steps),
            http_timeout_s=_float("TOOL_AGENT_HTTP_TIMEOUT_S", d.http_timeout_s, minimum=0.01),
            kb_top_k=_int("TOOL_AGENT_KB_TOP_K", d.kb_top_k),
            capture_content=_bool("TOOL_AGENT_CAPTURE_CONTENT", d.capture_content),
            kb_dir=Path(_env("TOOL_AGENT_KB_DIR", str(d.kb_dir))),
        )
