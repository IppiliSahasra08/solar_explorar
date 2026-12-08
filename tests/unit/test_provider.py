"""Unit tests for the LangChain LLM provider factory."""

from unittest.mock import MagicMock

import pytest

from src.config import Settings
from src.llm.provider import (
    ConfigurationError,
    UnsupportedProviderError,
    get_chat_model,
)


def test_missing_gemini_api_key_raises_configuration_error() -> None:
    settings = Settings(_env_file=None, gemini_api_key=None, google_api_key=None)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        get_chat_model(settings)


def test_blank_gemini_api_key_raises_configuration_error() -> None:
    settings = Settings(_env_file=None, gemini_api_key="   ", google_api_key=None)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        get_chat_model(settings)


def test_gemini_factory_initialization_uses_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_instance = MagicMock(name="ChatGoogleGenerativeAIInstance")
    mock_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr("src.llm.provider.ChatGoogleGenerativeAI", mock_cls)

    settings = Settings(
        _env_file=None,
        gemini_api_key="mock-gemini-key",
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        llm_temperature=0.35,
        llm_max_output_tokens=1500,
    )

    model = get_chat_model(settings)

    assert model is mock_instance
    mock_cls.assert_called_once_with(
        model="gemini-2.5-flash",
        api_key="mock-gemini-key",
        temperature=0.35,
        max_output_tokens=1500,
    )


def test_gemini_factory_loads_env_when_settings_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_instance = MagicMock(name="ChatGoogleGenerativeAIInstance")
    mock_cls = MagicMock(return_value=mock_instance)

    monkeypatch.setattr("src.llm.provider.ChatGoogleGenerativeAI", mock_cls)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "env-google-fallback")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

    monkeypatch.setattr(
        "src.llm.provider.get_settings",
        lambda: Settings(
            _env_file=None,
            google_api_key="env-google-fallback",
            llm_provider="gemini",
            llm_model="gemini-2.5-flash",
        ),
    )

    model = get_chat_model()

    assert model is mock_instance
    mock_cls.assert_called_once_with(
        model="gemini-2.5-flash",
        api_key="env-google-fallback",
        temperature=0.2,
        max_output_tokens=2000,
    )


@pytest.mark.parametrize("provider_name", ["openai", "anthropic", "unknown-provider"])
def test_unsupported_provider_raises_error(provider_name: str) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="mock-key",
        llm_provider=provider_name,
    )

    with pytest.raises(UnsupportedProviderError, match="Unsupported LLM provider"):
        get_chat_model(settings)
