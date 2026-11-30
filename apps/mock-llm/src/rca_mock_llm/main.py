"""Run the mock server:  uv run rca-mock-llm

Env: MOCK_LLM_HOST (127.0.0.1), MOCK_LLM_PORT (8090), MOCK_LLM_CONFIG (YAML files
or directories, separated by os.pathsep), MOCK_LLM_REQUIRE_AUTH (true),
MOCK_LLM_EMBED_DIM (256).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import uvicorn

from rca_mock_llm.api import create_app
from rca_mock_llm.config import load_config
from rca_mock_llm.embeddings import DEFAULT_DIM
from rca_mock_llm.engine import MockEngine

log = logging.getLogger("rca_mock_llm")

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE | _FALSE:
        return raw in _TRUE
    raise SystemExit(f"{name}={raw!r} is not a boolean")


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError as err:
        raise SystemExit(f"{name}={raw!r} is not an integer") from err


@dataclass(frozen=True)
class MockSettings:
    host: str = "127.0.0.1"  # admin endpoints are unauthenticated: keep it local
    port: int = 8090
    config_paths: tuple[Path, ...] = ()
    require_auth: bool = True
    embed_dim: int = DEFAULT_DIM

    @classmethod
    def from_env(cls) -> MockSettings:
        d = cls()
        raw_paths = os.environ.get("MOCK_LLM_CONFIG", "")
        return cls(
            host=os.environ.get("MOCK_LLM_HOST", d.host),
            port=_int_env("MOCK_LLM_PORT", d.port),
            config_paths=tuple(Path(p) for p in raw_paths.split(os.pathsep) if p.strip()),
            require_auth=_bool_env("MOCK_LLM_REQUIRE_AUTH", d.require_auth),
            embed_dim=_int_env("MOCK_LLM_EMBED_DIM", d.embed_dim),
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = MockSettings.from_env()
    config = load_config(settings.config_paths)
    log.info(
        "loaded %d chat rules, %d stubs, %d faults, models=%s",
        len(config.chat),
        len(config.stubs),
        len(config.faults),
        ",".join(config.models),
    )
    app = create_app(
        MockEngine(config), require_auth=settings.require_auth, embed_dim=settings.embed_dim
    )
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
