import pytest

from rca_llm import (
    LLMTimeoutError,
    PermanentError,
    RateLimitError,
    RetriesExhaustedError,
    RetryPolicy,
    TransientError,
)
from rca_llm.retry import call_with_retry, compute_delay


class _Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, s: float) -> None:
        self.calls.append(s)


def test_compute_delay_exponential_capped() -> None:
    p = RetryPolicy(max_attempts=10, base_delay_s=1.0, max_delay_s=5.0, jitter=0.0)
    assert [compute_delay(p, a, None, rand=lambda: 0.5) for a in (1, 2, 3, 4)] == [1, 2, 4, 5]


def test_compute_delay_honours_retry_after() -> None:
    p = RetryPolicy(base_delay_s=1.0, max_delay_s=30.0, jitter=0.0)
    assert compute_delay(p, 1, 7.0, rand=lambda: 0.5) == 7.0


def test_compute_delay_jitter_bounds() -> None:
    p = RetryPolicy(base_delay_s=2.0, max_delay_s=30.0, jitter=0.5)
    lo = compute_delay(p, 1, None, rand=lambda: 0.0)
    hi = compute_delay(p, 1, None, rand=lambda: 1.0)
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(3.0)


async def test_retries_then_succeeds() -> None:
    sleeps = _Sleeps()
    errors: list[Exception] = [RateLimitError("429", retry_after_s=3.0), TransientError("503")]

    async def fn() -> str:
        if errors:
            raise errors.pop(0)
        return "ok"

    p = RetryPolicy(max_attempts=4, base_delay_s=1.0, jitter=0.0)
    result, attempts = await call_with_retry(fn, p, sleep=sleeps, rand=lambda: 0.5)
    assert (result, attempts) == ("ok", 3)
    assert sleeps.calls == [3.0, 2.0]


async def test_permanent_error_not_retried() -> None:
    calls = 0

    async def fn() -> str:
        nonlocal calls
        calls += 1
        raise PermanentError("401 bad key")

    with pytest.raises(PermanentError):
        await call_with_retry(fn, RetryPolicy(), sleep=_Sleeps())
    assert calls == 1


async def test_exhaustion_wraps_last_error() -> None:
    async def fn() -> str:
        raise LLMTimeoutError("slow")

    with pytest.raises(RetriesExhaustedError) as ei:
        await call_with_retry(fn, RetryPolicy(max_attempts=3, jitter=0.0), sleep=_Sleeps())
    assert ei.value.attempts == 3
    assert isinstance(ei.value.last_error, LLMTimeoutError)


def test_policy_validation() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(jitter=1.5)


async def test_retry_after_beyond_cap_fails_fast() -> None:
    sleeps = _Sleeps()

    async def fn() -> str:
        raise RateLimitError("429", retry_after_s=120.0)

    p = RetryPolicy(max_attempts=5, max_retry_after_s=60.0)
    with pytest.raises(RetriesExhaustedError) as ei:
        await call_with_retry(fn, p, sleep=sleeps)
    assert ei.value.attempts == 1
    assert sleeps.calls == []


def test_retry_after_above_backoff_cap_is_honoured() -> None:
    p = RetryPolicy(max_delay_s=20.0, max_retry_after_s=60.0)
    assert compute_delay(p, 1, 45.0) == 45.0


@pytest.mark.parametrize("hint", [float("nan"), float("inf"), -3.0])
def test_invalid_retry_after_falls_back_to_backoff(hint: float) -> None:
    p = RetryPolicy(base_delay_s=1.0, jitter=0.0)
    assert compute_delay(p, 1, hint, rand=lambda: 0.5) == 1.0


def test_policy_rejects_non_finite_delays() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_delay_s=float("nan"))
