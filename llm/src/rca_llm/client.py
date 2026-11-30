"""LLMClient: provider call + timeouts + retries + cost/latency accounting.

Accounting notes:
- `usage` / `cost_usd` cover the successful attempt only; failed or timed-out
  attempts may still be billed by the provider but are not visible to us.
- `latency_s` is wall time including backoff sleeps.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from collections.abc import Callable
from types import TracebackType

from rca_llm.errors import LLMTimeoutError, UnknownModelPriceError
from rca_llm.pricing import PriceTable
from rca_llm.providers.base import Provider, ProviderResponse
from rca_llm.retry import Rand, RetryPolicy, Sleep, call_with_retry
from rca_llm.types import Completion, CompletionRequest

log = logging.getLogger(__name__)


def _positive_finite(name: str, value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number (got {value})")
    return value


class LLMClient:
    def __init__(
        self,
        provider: Provider,
        prices: PriceTable,
        *,
        retry: RetryPolicy | None = None,
        timeout_s: float = 60.0,
        total_timeout_s: float | None = 180.0,
        sleep: Sleep = asyncio.sleep,
        rand: Rand = random.random,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.provider = provider
        self.prices = prices
        self.retry = retry or RetryPolicy()
        self.timeout_s = _positive_finite("timeout_s", timeout_s)
        self.total_timeout_s = (
            None
            if total_timeout_s is None
            else _positive_finite("total_timeout_s", total_timeout_s)
        )
        self._sleep = sleep
        self._rand = rand
        self._clock = clock

    def has_price(self, model: str) -> bool:
        """Use at startup to fail fast on unpriced models (benchmarks need cost)."""
        try:
            self.prices.lookup(model)
        except UnknownModelPriceError:
            return False
        return True

    async def _attempt(self, request: CompletionRequest) -> ProviderResponse:
        try:
            return await asyncio.wait_for(self.provider.complete(request), self.timeout_s)
        except TimeoutError as err:
            raise LLMTimeoutError(f"no response within {self.timeout_s}s") from err

    def _cost(self, resp: ProviderResponse) -> float | None:
        # Never discard a (paid) response over a missing price entry.
        try:
            return self.prices.cost(resp.model, resp.usage)
        except UnknownModelPriceError:
            log.warning("no price for model %r; cost_usd=None", resp.model)
            return None

    async def _call(self, request: CompletionRequest) -> tuple[ProviderResponse, int]:
        return await call_with_retry(
            lambda: self._attempt(request), self.retry, sleep=self._sleep, rand=self._rand
        )

    async def complete(self, request: CompletionRequest) -> Completion:
        start = self._clock()
        try:
            resp, attempts = await asyncio.wait_for(self._call(request), self.total_timeout_s)
        except TimeoutError as err:
            raise LLMTimeoutError(
                f"overall deadline of {self.total_timeout_s}s exceeded (incl. retries)"
            ) from err
        return Completion(
            provider=self.provider.name,
            model=resp.model,
            content=resp.content,
            stop_reason=resp.stop_reason,
            usage=resp.usage,
            cost_usd=self._cost(resp),
            latency_s=self._clock() - start,
            attempts=attempts,
        )

    async def aclose(self) -> None:
        await self.provider.aclose()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()
