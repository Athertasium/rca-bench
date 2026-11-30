import base64
import math
import struct

import pytest

from rca_mock_llm.embeddings import embed, to_base64


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_deterministic_and_unit_length() -> None:
    v = embed("The capital of France is Paris.")
    assert v == embed("The capital of France is Paris.")
    assert len(v) == 256
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9)


def test_case_and_punctuation_insensitive() -> None:
    assert embed("Paris, France!") == embed("paris france")


def test_shared_words_are_more_similar() -> None:
    q = embed("what is the capital of france")
    near = embed("paris is the capital of france")
    far = embed("bananas are rich in potassium")
    assert _cos(q, near) > 0.5 > _cos(q, far)


def test_empty_text_is_a_unit_vector() -> None:
    v = embed("  ...  ", dim=8)
    assert v == [1.0, 0, 0, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("dim", [0, 4097])
def test_dim_bounds(dim: int) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        embed("x", dim)


def test_base64_is_little_endian_float32() -> None:
    v = embed("hello world", dim=16)
    decoded = struct.unpack("<16f", base64.b64decode(to_base64(v)))
    assert all(
        math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7) for a, b in zip(decoded, v, strict=True)
    )


def test_non_ascii_text_embeds_distinctly() -> None:
    assert embed("Привет мир") != embed("こんにちは")
    assert embed("Привет мир") != embed("")
