"""Provider protocol: one raw model call, no retries, no pricing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from rca_llm.types import CompletionRequest, ContentBlock, StopReason, Usage


@dataclass(frozen=True)
class ProviderResponse:
    model: str
    content: tuple[ContentBlock, ...]
    stop_reason: StopReason
    usage: Usage


class Provider(Protocol):
    name: str

    async def complete(self, request: CompletionRequest) -> ProviderResponse:
        """Make one call. Must raise rca_llm.errors types, never raw SDK errors."""
        ...

    async def aclose(self) -> None:
        """Release network resources (connection pools)."""
        ...
