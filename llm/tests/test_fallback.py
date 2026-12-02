import asyncio
from typing import Any

import pytest

from rca_llm import (
    CompletionRequest,
    LLMClient,
    LLMSettings,
    Message,
    PermanentError,
    PriceTable,
    RateLimitError,
    RetryPolicy,
    RouteUnavailableError,
    TextBlock,
    Usage,
    build_client,
)
from rca_llm.providers.base import ProviderResponse
from rca_llm.providers.fallback import FallbackProvider, Route
from rca_llm.providers.openrouter import ROUTES, OpenAICompatProvider, map_error

REQ = CompletionRequest(model="asked", messages=(Message.user("hi"),))
QUOTA = RouteUnavailableError("daily quota")
LIMITED = RateLimitError("429", retry_after_s=5)


class _Scripted:
    def __init__(self, name: str, *script: Exception | None) -> None:
        self.name = name
        self.script = list(script)
        self.models: list[str] = []
        self.closed = False

    async def complete(self, request: CompletionRequest) -> ProviderResponse:
        self.models.append(request.model)
        outcome = self.script.pop(0) if self.script else None
        if outcome:
            raise outcome
        return ProviderResponse(f"{self.name}-model", (TextBlock("ok"),), "end_turn", Usage(1, 1))

    async def aclose(self) -> None:
        self.closed = True


async def test_the_first_route_is_kept_while_it_works() -> None:
    a, b = _Scripted("a"), _Scripted("b")
    chain = FallbackProvider([Route(a), Route(b, "other")])
    for _ in range(3):
        assert (await chain.complete(REQ)).model == "a-model"
    assert a.models == ["asked"] * 3 and b.models == []
    await chain.aclose()
    assert a.closed and b.closed


async def test_an_exhausted_route_is_dropped_for_good() -> None:
    a, b = _Scripted("a", QUOTA), _Scripted("b")
    chain = FallbackProvider([Route(a), Route(b, "other")])
    for _ in range(2):
        assert (await chain.complete(REQ)).model == "b-model"
    assert len(a.models) == 1 and b.models == ["other"] * 2


async def test_no_route_left() -> None:
    chain = FallbackProvider([Route(_Scripted("a", QUOTA)), Route(_Scripted("b", QUOTA))])
    with pytest.raises(PermanentError, match="no LLM route left: daily quota; daily quota"):
        await chain.complete(REQ)


async def test_repeated_failures_cool_a_route_down() -> None:
    now = [0.0]
    a, b = _Scripted("a", LIMITED, LIMITED), _Scripted("b")
    chain = FallbackProvider(
        [Route(a), Route(b)], max_failures=2, cooldown_s=60, clock=lambda: now[0]
    )
    with pytest.raises(RateLimitError) as first:
        await chain.complete(REQ)
    assert first.value.retry_after_s == 5
    with pytest.raises(RateLimitError) as second:
        await chain.complete(REQ)
    assert second.value.retry_after_s is None  # the next attempt goes elsewhere at once
    assert (await chain.complete(REQ)).model == "b-model"
    now[0] = 61.0
    assert (await chain.complete(REQ)).model == "a-model"


async def test_all_cooling_down_uses_the_one_ready_first() -> None:
    a, b = _Scripted("a", LIMITED), _Scripted("b", LIMITED)
    chain = FallbackProvider([Route(a), Route(b)], max_failures=1)
    for _ in range(2):
        with pytest.raises(RateLimitError):
            await chain.complete(REQ)
    assert (await chain.complete(REQ)).model == "a-model"


async def test_a_long_retry_after_switches_at_once_through_the_client() -> None:
    now = [0.0]
    a, b = _Scripted("a", RateLimitError("429", retry_after_s=300)), _Scripted("b")
    chain = FallbackProvider([Route(a), Route(b)], clock=lambda: now[0])
    result = await LLMClient(chain, PriceTable({})).complete(REQ)
    assert result.model == "b-model" and result.attempts == 1
    now[0] = 299.0
    assert (await chain.complete(REQ)).model == "b-model"
    now[0] = 301.0
    assert (await chain.complete(REQ)).model == "a-model"


async def test_a_long_retry_after_without_another_route_is_reported() -> None:
    a, b = _Scripted("a", RateLimitError("429", retry_after_s=300)), _Scripted("b", QUOTA)
    chain = FallbackProvider([Route(b), Route(a)])
    with pytest.raises(RateLimitError) as exc:
        await chain.complete(REQ)
    assert exc.value.retry_after_s == 300


async def test_bad_requests_do_not_switch_routes() -> None:
    b = _Scripted("b")
    chain = FallbackProvider([Route(_Scripted("a", PermanentError("HTTP 400"))), Route(b)])
    with pytest.raises(PermanentError, match="400"):
        await chain.complete(REQ)
    assert b.models == []


async def test_client_timeouts_count_as_failures() -> None:
    class Hangs(_Scripted):
        async def complete(self, request: CompletionRequest) -> ProviderResponse:
            await asyncio.sleep(30)
            raise AssertionError("unreachable")

    chain = FallbackProvider([Route(Hangs("a")), Route(_Scripted("b"))], max_failures=1)
    client = LLMClient(
        chain, PriceTable({}), timeout_s=0.05,
        retry=RetryPolicy(max_attempts=2, base_delay_s=0),
    )  # fmt: skip
    result = await client.complete(REQ)
    assert result.model == "b-model" and result.attempts == 2


def test_routes_need_at_least_one() -> None:
    with pytest.raises(ValueError, match="route"):
        FallbackProvider([])


# --- configuration --------------------------------------------------------------------


def _env(monkeypatch: pytest.MonkeyPatch, fallbacks: str) -> LLMSettings:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_FALLBACKS", fallbacks)
    monkeypatch.setenv("OPENROUTER_API_KEY", "key-o")
    monkeypatch.setenv("NVIDIA_NEMOTRON_API_KEY", "key-n")
    monkeypatch.setenv("NVIDIA_KIMI_API_KEY", "key-k")
    return LLMSettings.from_env()


def test_each_key_is_used_with_its_own_model_only(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _env(monkeypatch, "nvidia-nemotron, nvidia-kimi")
    chain: Any = build_client(settings).provider
    assert isinstance(chain, FallbackProvider)
    used = [(r.provider._client.api_key, r.model) for r in chain.routes]  # type: ignore[attr-defined]
    assert used == [
        ("key-o", None),
        ("key-n", "nvidia/nemotron-3-ultra-550b-a55b"),
        ("key-k", "moonshotai/kimi-k3.1-pro"),
    ]


def test_fallback_settings_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="LLM_FALLBACKS"):
        _env(monkeypatch, "nope")
    settings = _env(monkeypatch, "nvidia-kimi")
    monkeypatch.delenv("NVIDIA_KIMI_API_KEY")
    with pytest.raises(PermanentError, match="NVIDIA_KIMI_API_KEY"):
        build_client(settings)


async def test_nvidia_calls_carry_their_options_and_a_free_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    route = ROUTES["nvidia-kimi"]
    provider = OpenAICompatProvider.for_route(route, api_key="k")
    seen: dict[str, Any] = {}

    async def create(**kwargs: Any) -> Any:
        seen.update(kwargs)
        message = SimpleNamespace(content="x", tool_calls=None)
        return SimpleNamespace(
            model=route.model,
            usage=None,
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
        )

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    response = await provider.complete(
        CompletionRequest(model=route.model, messages=(Message.user("hi"),))
    )
    assert seen["extra_body"] == {"reasoning_effort": "low"}
    assert response.model == f"nvidia-api/{route.model}"
    assert all(
        PriceTable.default().cost(f"nvidia-api/{r.model}", Usage(10**6, 10**6)) == 0
        for r in ROUTES.values()
    )
    await provider.aclose()


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_refused_keys_and_models_make_a_route_unavailable(status: int) -> None:
    import httpx2 as httpx
    import openai

    req = httpx.Request("POST", "https://x.test")
    err = openai.APIStatusError("no", response=httpx.Response(status, request=req), body=None)
    assert isinstance(map_error(err), RouteUnavailableError)
    daily = openai.APIStatusError(
        "Rate limit exceeded: free-models-per-day",
        response=httpx.Response(429, request=req), body=None,
    )  # fmt: skip
    assert isinstance(map_error(daily), RouteUnavailableError)
