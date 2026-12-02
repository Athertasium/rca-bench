"""rca_llm: provider-agnostic LLM client with retries, timeouts and cost tracking."""

from rca_llm.client import LLMClient
from rca_llm.config import LLMSettings, build_client
from rca_llm.errors import (
    LLMError,
    LLMTimeoutError,
    PermanentError,
    RateLimitError,
    RetriesExhaustedError,
    RetryableError,
    RouteUnavailableError,
    TransientError,
    UnknownModelPriceError,
)
from rca_llm.pricing import ModelPrice, PriceTable
from rca_llm.providers import FakeProvider, Provider, ProviderResponse
from rca_llm.retry import RetryPolicy
from rca_llm.types import (
    Completion,
    CompletionRequest,
    ContentBlock,
    CostSummary,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
    summarize,
)

__all__ = [
    "Completion",
    "CompletionRequest",
    "ContentBlock",
    "CostSummary",
    "FakeProvider",
    "LLMClient",
    "LLMError",
    "LLMSettings",
    "LLMTimeoutError",
    "Message",
    "ModelPrice",
    "PermanentError",
    "PriceTable",
    "Provider",
    "ProviderResponse",
    "RateLimitError",
    "RetriesExhaustedError",
    "RetryPolicy",
    "RetryableError",
    "RouteUnavailableError",
    "TextBlock",
    "ToolResultBlock",
    "ToolSpec",
    "ToolUseBlock",
    "TransientError",
    "UnknownModelPriceError",
    "Usage",
    "build_client",
    "summarize",
]
