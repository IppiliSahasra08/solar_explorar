"""Central LangChain chat-model factory with provider registry."""

from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings, get_settings


class ConfigurationError(ValueError):
    """Raised when required provider configuration or credentials are missing."""


class UnsupportedProviderError(ValueError):
    """Raised when an unknown or unconfigured LLM provider is requested."""


def _build_gemini_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate LangChain's ChatGoogleGenerativeAI from Settings."""
    api_key = settings.resolve_gemini_api_key()
    if not api_key:
        raise ConfigurationError(
            "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY as fallback) "
            "in the environment or .env file."
        )

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=api_key,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
    )


_PROVIDER_BUILDERS: dict[str, Callable[[Settings], BaseChatModel]] = {
    "gemini": _build_gemini_chat_model,
}


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Return a configured LangChain BaseChatModel for the active LLM provider."""
    resolved_settings = settings if settings is not None else get_settings()
    provider = resolved_settings.llm_provider.strip().lower()

    builder = _PROVIDER_BUILDERS.get(provider)
    if builder is None:
        supported = ", ".join(sorted(_PROVIDER_BUILDERS))
        raise UnsupportedProviderError(
            f"Unsupported LLM provider '{resolved_settings.llm_provider}'. "
            f"Supported providers: {supported}."
        )

    return builder(resolved_settings)
