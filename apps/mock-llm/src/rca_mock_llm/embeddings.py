"""Deterministic embeddings by feature hashing.

Each lower-cased (Unicode) word is hashed to a dimension and a sign; the counts are
log-scaled and L2-normalised. Texts that share words get high cosine
similarity, so pgvector retrieval in the target apps behaves sensibly while
staying fully offline and reproducible across machines and runs.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import struct
from collections import Counter

DEFAULT_DIM = 256
MAX_DIM = 4096
_WORD = re.compile(r"\w+")  # Unicode words, so non-ASCII text embeds too


def _slot(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dim, (1.0 if (value >> 63) & 1 else -1.0)


def embed(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    if not 1 <= dim <= MAX_DIM:
        raise ValueError(f"dimensions must be 1..{MAX_DIM}")
    vec = [0.0] * dim
    for token, count in Counter(_WORD.findall(text.lower())).items():
        index, sign = _slot(token, dim)
        vec[index] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:  # no words: a fixed unit vector (never NaN)
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def to_base64(vec: list[float]) -> str:
    """OpenAI ``encoding_format=base64``: little-endian float32 array."""
    return base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii")
