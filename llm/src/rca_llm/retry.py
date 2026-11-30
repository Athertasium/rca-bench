"""Exponential backoff with jitter; honours provider retry-after hints."""

from __future__ import annotations

import asyncio
import logging
import math
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from rca_llm.errors import RetriesExhaustedError, RetryableError

Sleep = Callable[[float], Awaitable[None]]
Rand = Callable[[], float]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 20.0
    jitter: float = 0.25  # +/- fraction of the computed delay
    # A server-provided retry-after is honoured in full up to this cap; beyond it we
    # stop retrying instead of retrying early into another 429.
    max_retry_after_s: float = 60.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        delays = (self.base_delay_s, self.max_delay_s, self.max_retry_after_s)
        if any(not math.isfinite(d) or d < 0 for d in delays):
            raise ValueError("delays must be finite and >= 0")
        if not 0.0 <= self.jitter <= 1.0:
            raise ValueError("jitter must be within [0, 1]")


def _valid_hint(retry_after_s: float | None) -> float | None:
    if retry_after_s is None or not math.isfinite(retry_after_s) or retry_after_s < 0:
        return None
    return retry_after_s


def compute_delay(
    policy: RetryPolicy, attempt: int, retry_after_s: float | None, rand: Rand = random.random
) -> float | None:
    """Delay before retry number `attempt` (1-based); None means "do not retry"."""
    hint = _valid_hint(retry_after_s)
    if hint is not None:
        return hint if hint <= policy.max_retry_after_s else None
    base = min(policy.base_delay_s * float(2 ** (attempt - 1)), policy.max_delay_s)
    spread = base * policy.jitter
    return base - spread + 2 * spread * rand()


async def call_with_retry[T](
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    sleep: Sleep = asyncio.sleep,
    rand: Rand = random.random,
) -> tuple[T, int]:
    """Run `fn`, retrying RetryableError. Returns (result, attempts used)."""
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await fn(), attempt
        except RetryableError as err:
            delay = compute_delay(policy, attempt, err.retry_after_s, rand)
            if attempt == policy.max_attempts or delay is None:
                raise RetriesExhaustedError(attempt, err) from err
            log.warning("llm call failed (%s); retry %d in %.2fs", err, attempt, delay)
            await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
