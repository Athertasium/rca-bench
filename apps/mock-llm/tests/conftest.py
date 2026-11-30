from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rca_mock_llm.api import create_app
from rca_mock_llm.config import MockConfig, load_config
from rca_mock_llm.engine import MockEngine

EXAMPLE = Path(__file__).resolve().parent.parent / "responses" / "example.yaml"
AUTH = {"Authorization": "Bearer test-key"}


@pytest.fixture
def example_path() -> Path:
    return EXAMPLE


@pytest.fixture
def config() -> MockConfig:
    return load_config([EXAMPLE])


@pytest.fixture
def engine(config: MockConfig) -> MockEngine:
    return MockEngine(config)


@pytest.fixture
def client(engine: MockEngine) -> TestClient:
    return TestClient(create_app(engine), headers=AUTH)
