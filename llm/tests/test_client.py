import asyncio

import pytest

from rca_llm import (
    CompletionRequest,
    FakeProvider,
    LLMClient,
    LLMTimeoutError,
    Message,
    ModelPrice,
    PriceTable,
    RateLimitError,
    RetriesExhaustedError,
    RetryPolicy,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
    summarize,
)
from rca_llm.providers.base import ProviderResponse

PRICES = PriceTable({"m": ModelPrice(input_per_mtok=1.0, output_per_mtok=2.0)})


def _resp(text: str = "hi", usage: Usage | None = None, model: str = "m") -> ProviderResponse:
    return ProviderResponse(
        model=model,
        content=(TextBlock(text),),
        stop_reason="end_turn",
        usage=usage or Usage(input_tokens=1_000, output_tokens=500),
    )


def _req(**kw: object) -> CompletionRequest:
    return CompletionRequest(model="m", messages=(Message.user("q"),), **kw)  # type: ignore[arg-type]


async def _no_sleep(_: float) -> None:
    return None


def _client(fake: FakeProvider, **kw: object) -> LLMClient:
    return LLMClient(fake, PRICES, sleep=_no_sleep, **kw)  # type: ignore[arg-type]


async def test_complete_adds_cost_latency_attempts() -> None:
    fake = FakeProvider([_resp()])
    c = await _client(fake).complete(_req())
    assert c.text == "hi"
    assert c.provider == "fake"
    assert c.cost_usd == pytest.approx(1_000 / 1e6 * 1.0 + 500 / 1e6 * 2.0)
    assert c.attempts == 1
    assert c.latency_s >= 0
    assert fake.requests[0].model == "m"


async def test_retries_counted_in_attempts() -> None:
    fake = FakeProvider([RateLimitError("429"), _resp()])
    c = await _client(fake).complete(_req())
    assert c.attempts == 2


async def test_timeout_is_retryable_then_exhausts() -> None:
    async def slow() -> ProviderResponse:
        await asyncio.sleep(1)
        return _resp()

    fake = FakeProvider([slow, slow])
    client = _client(fake, timeout_s=0.01, retry=RetryPolicy(max_attempts=2, jitter=0.0))
    with pytest.raises(RetriesExhaustedError) as ei:
        await client.complete(_req())
    assert isinstance(ei.value.last_error, LLMTimeoutError)


async def test_unknown_price_keeps_paid_response() -> None:
    client = _client(FakeProvider([_resp(text="keep me", model="other")]))
    c = await client.complete(_req())
    assert c.text == "keep me"
    assert c.cost_usd is None
    assert client.has_price("m") is True
    assert client.has_price("other") is False


async def test_overall_deadline_caps_retries() -> None:
    async def slow() -> ProviderResponse:
        await asyncio.sleep(1)
        return _resp()

    client = LLMClient(
        FakeProvider([slow] * 10),
        PRICES,
        timeout_s=0.05,
        total_timeout_s=0.12,
        retry=RetryPolicy(max_attempts=10, base_delay_s=0.0, jitter=0.0),
    )
    with pytest.raises(LLMTimeoutError, match="overall deadline"):
        await client.complete(_req())


async def test_async_context_manager_closes_provider() -> None:
    fake = FakeProvider([_resp()])
    async with _client(fake) as client:
        await client.complete(_req())
    assert fake.closed is True


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_bad_timeouts(bad: float) -> None:
    with pytest.raises(ValueError):
        _client(FakeProvider([]), timeout_s=bad)
    with pytest.raises(ValueError):
        _client(FakeProvider([]), total_timeout_s=bad)


async def test_tool_calls_round_trip() -> None:
    tool = ToolSpec(name="get_span", description="d", input_schema={"type": "object"})
    resp = ProviderResponse(
        model="m",
        content=(ToolUseBlock(id="t1", name="get_span", input={"span_id": "s"}),),
        stop_reason="tool_use",
        usage=Usage(input_tokens=10, output_tokens=10),
    )
    fake = FakeProvider([resp])
    c = await _client(fake).complete(_req(tools=(tool,)))
    assert c.stop_reason == "tool_use"
    assert c.tool_calls[0].input == {"span_id": "s"}
    assert fake.requests[0].tools == (tool,)


async def test_fake_provider_exhausted_script() -> None:
    with pytest.raises(AssertionError, match="no scripted"):
        await _client(FakeProvider([])).complete(_req())


async def test_summarize_totals() -> None:
    fake = FakeProvider([_resp(), _resp()])
    client = _client(fake)
    cs = [await client.complete(_req()), await client.complete(_req())]
    s = summarize(cs)
    assert s.calls == 2
    assert s.usage == Usage(input_tokens=2_000, output_tokens=1_000)
    assert s.cost_usd == pytest.approx(2 * 0.002)
    assert s.unpriced_calls == 0


def test_request_validation() -> None:
    with pytest.raises(ValueError):
        CompletionRequest(model="m", messages=())
    with pytest.raises(ValueError):
        CompletionRequest(model="m", messages=(Message.user("q"),), max_tokens=0)
