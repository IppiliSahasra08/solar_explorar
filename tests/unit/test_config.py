"""Unit tests for centralized Pydantic Settings configuration."""

import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings

ENV_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_TEMPERATURE",
    "LLM_MAX_OUTPUT_TOKENS",
    "CHROMA_COLLECTION",
    "TOP_K_VECTOR",
    "FINAL_TOP_N",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure host environment variables do not leak into configuration tests."""
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_default_configuration_values() -> None:
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-2.5-flash"
    assert settings.llm_temperature == 0.2
    assert settings.llm_max_output_tokens == 2000
    assert settings.chroma_collection == "solar_knowledge"
    assert settings.top_k_vector == 20
    assert settings.final_top_n == 5
    assert settings.resolve_gemini_api_key() is None


def test_environment_variable_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("LLM_PROVIDER", " Gemini ")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "4096")
    monkeypatch.setenv("CHROMA_COLLECTION", "solar_knowledge")
    monkeypatch.setenv("TOP_K_VECTOR", "30")
    monkeypatch.setenv("FINAL_TOP_N", "8")

    settings = Settings(_env_file=None)

    assert settings.resolve_gemini_api_key() == "test-gemini-key"
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-2.5-pro"
    assert settings.llm_temperature == 0.5
    assert settings.llm_max_output_tokens == 4096
    assert settings.chroma_collection == "solar_knowledge"
    assert settings.top_k_vector == 30
    assert settings.final_top_n == 8


def test_google_api_key_fallback_and_gemini_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback-google-key")
    settings_fallback = Settings(_env_file=None)
    assert settings_fallback.resolve_gemini_api_key() == "fallback-google-key"

    monkeypatch.setenv("GEMINI_API_KEY", "primary-gemini-key")
    settings_primary = Settings(_env_file=None)
    assert settings_primary.resolve_gemini_api_key() == "primary-gemini-key"


def test_optional_dotenv_file_loading(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dotenv-test-key\nLLM_MODEL=gemini-2.5-flash\nTOP_K_VECTOR=25\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.resolve_gemini_api_key() == "dotenv-test-key"
    assert settings.top_k_vector == 25


def test_api_key_not_exposed_in_repr_or_str(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_marker = "unit-test-secret-do-not-leak"
    monkeypatch.setenv("GEMINI_API_KEY", secret_marker)

    settings = get_settings()

    assert secret_marker not in repr(settings)
    assert secret_marker not in str(settings)


def test_validation_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, top_k_vector=5, final_top_n=10)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_temperature=-0.1)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_model="   ")
