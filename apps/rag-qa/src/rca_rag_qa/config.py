"""Settings from environment variables (every knob a fault might turn lives here)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]  # apps/rag-qa
DEFAULT_CORPUS = APP_ROOT / "corpus"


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
    database_url: str
    llm_base_url: str = "http://localhost:8090/v1"
    llm_api_key: str = "mock-key"
    llm_provider: str = "openai"  # gen_ai.provider.name: the API flavour spoken
    chat_model: str = "mock-model"
    embed_model: str = "mock-embed"
    embed_dim: int = 256
    temperature: float = 0.0
    max_tokens: int = 512
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_max_backoff_s: float = 10.0
    top_k: int = 3
    min_score: float = 0.2  # cosine similarity a chunk needs to be used as context
    chunk_size: int = 300  # characters
    capture_content: bool = True  # record prompts/completions on GenAI spans
    corpus_dir: Path = DEFAULT_CORPUS

    @classmethod
    def from_env(cls) -> Settings:
        dsn = _env("RAG_DATABASE_URL", os.environ.get("DATABASE_URL", ""))
        if not dsn:
            raise ConfigError("RAG_DATABASE_URL (or DATABASE_URL) is required")
        mock_url = _env("MOCK_LLM_URL", "http://localhost:8090").rstrip("/")
        d = cls(database_url=dsn)
        return cls(
            database_url=dsn,
            llm_base_url=_env("RAG_LLM_BASE_URL", f"{mock_url}/v1"),
            llm_api_key=_env("RAG_LLM_API_KEY", d.llm_api_key),
            llm_provider=_env("RAG_LLM_PROVIDER", d.llm_provider),
            chat_model=_env("RAG_CHAT_MODEL", d.chat_model),
            embed_model=_env("RAG_EMBED_MODEL", d.embed_model),
            embed_dim=_int("RAG_EMBED_DIM", d.embed_dim),
            temperature=_float("RAG_TEMPERATURE", d.temperature, maximum=2.0),
            max_tokens=_int("RAG_MAX_TOKENS", d.max_tokens),
            llm_timeout_s=_float("RAG_LLM_TIMEOUT_S", d.llm_timeout_s, minimum=0.01),
            llm_max_retries=_int("RAG_LLM_MAX_RETRIES", d.llm_max_retries, minimum=0),
            llm_max_backoff_s=_float("RAG_LLM_MAX_BACKOFF_S", d.llm_max_backoff_s),
            top_k=_int("RAG_TOP_K", d.top_k),
            min_score=_float("RAG_MIN_SCORE", d.min_score, minimum=-1.0, maximum=1.0),
            chunk_size=_int("RAG_CHUNK_SIZE", d.chunk_size, minimum=50),
            capture_content=_bool("RAG_CAPTURE_CONTENT", d.capture_content),
            corpus_dir=Path(_env("RAG_CORPUS_DIR", str(d.corpus_dir))),
        )
