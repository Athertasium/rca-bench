"""Settings from environment + client factory."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, cast, get_args

from rca_llm.client import LLMClient
from rca_llm.pricing import PriceTable
from rca_llm.providers.base import Provider
from rca_llm.providers.fake import FakeProvider, ScriptItem
from rca_llm.retry import RetryPolicy

ProviderName = Literal["anthropic", "fake"]
DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass(frozen=True)
class LLMSettings:
    provider: ProviderName = "anthropic"
    model: str = DEFAULT_MODEL
    timeout_s: float = 60.0
    max_attempts: int = 4

    @classmethod
    def from_env(cls) -> LLMSettings:
        provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
        if provider not in get_args(ProviderName):
            raise ValueError(f"LLM_PROVIDER={provider!r}; expected one of {get_args(ProviderName)}")
        return cls(
            provider=cast(ProviderName, provider),
            model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
            timeout_s=_env_number("LLM_TIMEOUT_S", 60.0, float),
            max_attempts=_env_number("LLM_MAX_ATTEMPTS", 4, int),
        )


def _env_number[N: (int, float)](name: str, default: N, kind: type[N]) -> N:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return kind(raw)
    except ValueError as err:
        raise ValueError(f"{name}={raw!r} is not a valid {kind.__name__}") from err


def build_client(
    settings: LLMSettings,
    *,
    prices: PriceTable | None = None,
    api_key: str | None = None,
    fake_script: Iterable[ScriptItem] = (),
) -> LLMClient:
    provider: Provider
    if settings.provider == "fake":
        provider = FakeProvider(fake_script)
    else:
        from rca_llm.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(api_key=api_key)
    return LLMClient(
        provider,
        prices or PriceTable.default(),
        retry=RetryPolicy(max_attempts=settings.max_attempts),
        timeout_s=settings.timeout_s,
    )
