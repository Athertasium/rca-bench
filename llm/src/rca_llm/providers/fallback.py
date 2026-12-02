"""Try a list of (provider, model) routes in order.

A route is dropped for good when it cannot work any more (quota exhausted, key or model
refused) and skipped for `cooldown_s` after `max_failures` consecutive retryable failures
(rate limit, 5xx, timeout). Below that the error goes to LLMClient, whose retry policy
tries again. A retry-after over `max_wait_s` moves on at once when another route is ready
(LLMClient would wait it out, or give up). The route stays in use until it fails: models
are not mixed needlessly, and
`ProviderResponse.model` says which one answered. A bad request (400) is not a route
problem and is raised as is.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from rca_llm.errors import LLMError, PermanentError, RetryableError, RouteUnavailableError
from rca_llm.providers.base import Provider, ProviderResponse
from rca_llm.types import CompletionRequest

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Route:
    provider: Provider
    model: str | None = None  # None = the requested model

    def describe(self, requested: str) -> str:
        return f"{self.provider.name} {self.model or requested}"


@dataclass(frozen=True)
class _Health:
    failures: int = 0
    skip_until: float = 0.0
    dead: LLMError | None = None


class FallbackProvider:
    name = "fallback"

    def __init__(
        self,
        routes: Sequence[Route],
        *,
        max_failures: int = 3,
        cooldown_s: float = 120.0,
        max_wait_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not routes:
            raise ValueError("at least one route is needed")
        self.routes = tuple(routes)
        self.max_failures = max_failures
        self.cooldown_s = cooldown_s
        self.max_wait_s = max_wait_s
        self._clock = clock
        self._health = [_Health() for _ in routes]

    def _pick(self) -> int:
        """First healthy route; when all live ones are cooling down, the one ready first."""
        alive = [i for i, h in enumerate(self._health) if h.dead is None]
        if not alive:
            reasons = "; ".join(str(h.dead) for h in self._health)
            raise PermanentError(f"no LLM route left: {reasons}")
        now = self._clock()
        ready = [i for i in alive if self._health[i].skip_until <= now]
        return ready[0] if ready else min(alive, key=lambda i: self._health[i].skip_until)

    def _long_wait(self, index: int, err: RetryableError) -> bool:
        """Skip a route that asked for a long wait, if another one is ready now."""
        wait = err.retry_after_s or 0.0
        now = self._clock()
        others = (h for i, h in enumerate(self._health) if i != index)
        if wait <= self.max_wait_s or not any(
            h.dead is None and h.skip_until <= now for h in others
        ):
            return False
        self._health[index] = _Health(skip_until=now + wait)
        return True

    def _failed(self, index: int) -> bool:
        """Count a retryable failure; True when the route is now cooling down."""
        failures = self._health[index].failures + 1
        if failures < self.max_failures:
            self._health[index] = replace(self._health[index], failures=failures)
            return False
        self._health[index] = _Health(skip_until=self._clock() + self.cooldown_s)
        return True

    async def complete(self, request: CompletionRequest) -> ProviderResponse:
        while True:
            index = self._pick()
            route = self.routes[index]
            name = route.describe(request.model)
            try:
                response = await route.provider.complete(
                    replace(request, model=route.model or request.model)
                )
            except RouteUnavailableError as err:
                log.warning("LLM route %s dropped: %s", name, err)
                self._health[index] = _Health(dead=err)
                continue
            except (RetryableError, asyncio.CancelledError) as err:
                if isinstance(err, RetryableError) and self._long_wait(index, err):
                    log.warning("LLM route %s skipped for %.0fs", name, err.retry_after_s)
                    continue
                # CancelledError: LLMClient's per-attempt timeout
                if self._failed(index):
                    log.warning("LLM route %s skipped for %.0fs", name, self.cooldown_s)
                    if isinstance(err, RetryableError):
                        # retry at once on the next route, not after this route's retry-after
                        raise type(err)(str(err)) from err
                raise
            self._health[index] = _Health()
            return response

    async def aclose(self) -> None:
        for route in self.routes:
            await route.provider.aclose()
