"""Token -> USD cost from a price table (USD per million tokens)."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

from rca_llm.errors import UnknownModelPriceError
from rca_llm.types import Usage

_MTOK = 1_000_000
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    # Optional prompt-length tier: when total input tokens exceed the threshold,
    # input/output are billed at the long-context rates.
    long_context_threshold: int | None = None
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, int | float) and (value < 0 or value != value):
                raise ValueError(f"{name} must not be negative or NaN (got {value})")
        if self.cache_read_per_mtok is None:
            object.__setattr__(
                self, "cache_read_per_mtok", self.input_per_mtok * CACHE_READ_MULTIPLIER
            )
        if self.cache_write_per_mtok is None:
            object.__setattr__(
                self, "cache_write_per_mtok", self.input_per_mtok * CACHE_WRITE_MULTIPLIER
            )

    def rates(self, usage: Usage) -> tuple[float, float, float, float]:
        """(input, output, cache_read, cache_write) USD/MTok for this request size.

        In the long-context tier, cache rates scale by the same factor as input,
        so cached long prompts are not billed at short-prompt rates.
        """
        assert self.cache_read_per_mtok is not None  # set in __post_init__  # noqa: S101
        assert self.cache_write_per_mtok is not None  # noqa: S101
        in_rate, out_rate = self.input_per_mtok, self.output_per_mtok
        read_rate, write_rate = self.cache_read_per_mtok, self.cache_write_per_mtok
        threshold = self.long_context_threshold
        if threshold is None or usage.total_input_tokens <= threshold:
            return in_rate, out_rate, read_rate, write_rate
        long_in = self.long_input_per_mtok if self.long_input_per_mtok is not None else in_rate
        long_out = self.long_output_per_mtok if self.long_output_per_mtok is not None else out_rate
        scale = long_in / in_rate if in_rate > 0 else 1.0
        return long_in, long_out, read_rate * scale, write_rate * scale

    def cost(self, usage: Usage) -> float:
        in_rate, out_rate, read_rate, write_rate = self.rates(usage)
        return (
            usage.input_tokens * in_rate
            + usage.output_tokens * out_rate
            + usage.cache_read_tokens * read_rate
            + usage.cache_write_tokens * write_rate
        ) / _MTOK


class PriceTable:
    def __init__(self, models: Mapping[str, ModelPrice]) -> None:
        self._models: Mapping[str, ModelPrice] = MappingProxyType(dict(models))

    @property
    def models(self) -> Mapping[str, ModelPrice]:
        return self._models

    def lookup(self, model: str) -> ModelPrice:
        """Exact match, else longest key that prefixes the model id (dated ids)."""
        if model in self._models:
            return self._models[model]
        matches = [k for k in self._models if model.startswith(k)]
        if not matches:
            raise UnknownModelPriceError(f"no price for model {model!r}")
        return self._models[max(matches, key=len)]

    def cost(self, model: str, usage: Usage) -> float:
        return self.lookup(model).cost(usage)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> PriceTable:
        models = data.get("models", {})
        if not isinstance(models, Mapping):
            raise ValueError("price table must have a [models] table")
        return cls({name: ModelPrice(**fields) for name, fields in models.items()})

    @classmethod
    def from_toml(cls, path: Path) -> PriceTable:
        with path.open("rb") as f:
            return cls.from_mapping(tomllib.load(f))

    @classmethod
    def default(cls) -> PriceTable:
        text = resources.files("rca_llm").joinpath("prices.toml").read_text(encoding="utf-8")
        return cls.from_mapping(tomllib.loads(text))
