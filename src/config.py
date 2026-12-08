"""Centralized application configuration loaded from environment and optional .env file."""

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for the Solar Explorar RAG application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    gemini_api_key: SecretStr | None = Field(default=None)
    google_api_key: SecretStr | None = Field(default=None)

    llm_provider: str = Field(default="gemini", min_length=1)
    llm_model: str = Field(default="gemini-2.5-flash", min_length=1)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=2000, ge=1)

    chroma_collection: str = Field(default="solar_knowledge", min_length=1)
    top_k_vector: int = Field(default=20, ge=1)
    final_top_n: int = Field(default=5, ge=1)

    @field_validator("llm_provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("LLM_PROVIDER must not be empty.")
        return cleaned

    @field_validator("llm_model", "chroma_collection")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configuration string value must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_retrieval_bounds(self) -> "Settings":
        if self.final_top_n > self.top_k_vector:
            raise ValueError(
                f"FINAL_TOP_N ({self.final_top_n}) cannot exceed TOP_K_VECTOR ({self.top_k_vector})."
            )
        return self

    def resolve_gemini_api_key(self) -> str | None:
        """Return GEMINI_API_KEY if set, falling back to GOOGLE_API_KEY."""
        for candidate in (self.gemini_api_key, self.google_api_key):
            if candidate is not None:
                raw = candidate.get_secret_value().strip()
                if raw:
                    return raw
        return None


def get_settings() -> Settings:
    """Instantiate Settings from the active environment and optional .env file."""
    return Settings()
