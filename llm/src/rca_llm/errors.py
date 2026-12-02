"""Error hierarchy. Providers translate SDK errors into these."""

from __future__ import annotations


class LLMError(Exception):
    """Base class for all rca_llm errors."""


class RetryableError(LLMError):
    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class RateLimitError(RetryableError):
    """HTTP 429."""


class TransientError(RetryableError):
    """5xx, overloaded, connection reset."""


class LLMTimeoutError(RetryableError):
    """Request exceeded its timeout."""


class PermanentError(LLMError):
    """Auth, bad request, missing config: retrying will not help."""


class RouteUnavailableError(PermanentError):
    """This key/model cannot serve any more (quota exhausted, refused): use another one."""


class UnknownModelPriceError(LLMError):
    """No price entry for a model while strict pricing is on."""


class RetriesExhaustedError(LLMError):
    def __init__(self, attempts: int, last_error: RetryableError) -> None:
        super().__init__(f"gave up after {attempts} attempts: {last_error}")
        self.attempts = attempts
        self.last_error = last_error
