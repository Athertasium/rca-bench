"""Scripted in-memory provider for tests."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable

from rca_llm.providers.base import ProviderResponse
from rca_llm.types import CompletionRequest

ScriptItem = ProviderResponse | Exception | Callable[[], Awaitable[ProviderResponse]]


class FakeProvider:
    """Returns/raises scripted items in order and records every request."""

    name = "fake"

    def __init__(self, script: Iterable[ScriptItem]) -> None:
        self._script: list[ScriptItem] = list(script)
        self._requests: list[CompletionRequest] = []

    @property
    def requests(self) -> tuple[CompletionRequest, ...]:
        return tuple(self._requests)

    closed = False

    async def aclose(self) -> None:
        self.closed = True

    async def complete(self, request: CompletionRequest) -> ProviderResponse:
        self._requests.append(request)
        if not self._script:
            raise AssertionError("FakeProvider: no scripted responses left")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ProviderResponse):
            return item
        return await item()
