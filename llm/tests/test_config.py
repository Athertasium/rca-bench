import pytest

from rca_llm import FakeProvider, LLMSettings, build_client
from rca_llm.providers.anthropic import AnthropicProvider


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("LLM_TIMEOUT_S", "30")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    s = LLMSettings.from_env()
    assert s == LLMSettings(
        provider="anthropic", model="claude-haiku-5-5", timeout_s=30.0, max_attempts=2
    )


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_TIMEOUT_S", "LLM_MAX_ATTEMPTS"):
        monkeypatch.delenv(k, raising=False)
    s = LLMSettings.from_env()
    assert s.provider == "anthropic"
    assert s.timeout_s == 60.0


def test_settings_reject_bad_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        LLMSettings.from_env()
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_TIMEOUT_S", "abc")
    with pytest.raises(ValueError, match="LLM_TIMEOUT_S"):
        LLMSettings.from_env()


def test_build_client_fake_and_anthropic() -> None:
    fake = build_client(LLMSettings(provider="fake"), fake_script=[])
    assert isinstance(fake.provider, FakeProvider)
    real = build_client(LLMSettings(provider="anthropic"), api_key="test-key")
    assert isinstance(real.provider, AnthropicProvider)
