from pathlib import Path

import pytest

from rca_llm import ModelPrice, PriceTable, UnknownModelPriceError, Usage


def _table() -> PriceTable:
    return PriceTable(
        {
            "claude-sonnet-5-5": ModelPrice(
                input_per_mtok=2.0,
                output_per_mtok=10.0,
                cache_read_per_mtok=0.2,
                cache_write_per_mtok=2.5,
            ),
            "claude-haiku-5-5": ModelPrice(
                input_per_mtok=0.10,
                output_per_mtok=0.50,
                cache_read_per_mtok=0.01,
                cache_write_per_mtok=0.125,
                long_context_threshold=100_000,
                long_input_per_mtok=0.50,
                long_output_per_mtok=2.50,
            ),
        }
    )


def test_basic_cost() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000)
    assert _table().cost("claude-sonnet-5-5", usage) == pytest.approx(2.0 + 1.0)


def test_cache_tokens_priced_separately() -> None:
    usage = Usage(
        input_tokens=0, output_tokens=0, cache_read_tokens=1_000_000, cache_write_tokens=1_000_000
    )
    assert _table().cost("claude-sonnet-5-5", usage) == pytest.approx(0.2 + 2.5)


def test_long_context_tier_applies_above_threshold() -> None:
    short = Usage(input_tokens=100_000, output_tokens=1_000_000)
    long = Usage(input_tokens=100_001, output_tokens=1_000_000)
    t = _table()
    assert t.cost("claude-haiku-5-5", short) == pytest.approx(0.01 + 0.50)
    assert t.cost("claude-haiku-5-5", long) == pytest.approx(100_001 * 0.50 / 1e6 + 2.50)


def test_dated_model_id_matches_longest_prefix() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=0)
    assert _table().cost("claude-sonnet-5-5-20261001", usage) == pytest.approx(2.0)


def test_unknown_model_raises() -> None:
    with pytest.raises(UnknownModelPriceError):
        _table().cost("gpt-unknown", Usage())


def test_default_table_loads_bundled_prices() -> None:
    t = PriceTable.default()
    assert "claude-haiku-5-5" in t.models
    assert t.cost("claude-haiku-5-5", Usage(input_tokens=100_000)) == pytest.approx(0.01)
    # above the 100K prompt threshold the long-context rate applies
    assert t.cost("claude-haiku-5-5", Usage(input_tokens=1_000_000)) == pytest.approx(0.50)


def test_from_toml(tmp_path: Path) -> None:
    p = tmp_path / "prices.toml"
    p.write_text(
        '[models."m-1"]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n',
        encoding="utf-8",
    )
    t = PriceTable.from_toml(p)
    assert t.cost("m-1", Usage(input_tokens=1_000_000, output_tokens=1_000_000)) == 3.0
    # cache prices default to input price multiples when omitted
    assert t.models["m-1"].cache_read_per_mtok == pytest.approx(0.1)
    assert t.models["m-1"].cache_write_per_mtok == pytest.approx(1.25)


def test_from_toml_rejects_negative(tmp_path: Path) -> None:
    p = tmp_path / "prices.toml"
    p.write_text('[models."m"]\ninput_per_mtok = -1\noutput_per_mtok = 1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="negative"):
        PriceTable.from_toml(p)


def test_long_tier_scales_cache_rates() -> None:
    # 100_001 cache-read tokens push haiku into the long tier (input x5).
    usage = Usage(input_tokens=0, output_tokens=0, cache_read_tokens=100_001)
    assert _table().cost("claude-haiku-5-5", usage) == pytest.approx(100_001 * 0.05 / 1e6)


def test_nan_price_rejected() -> None:
    with pytest.raises(ValueError, match="NaN"):
        ModelPrice(input_per_mtok=float("nan"), output_per_mtok=1.0)
