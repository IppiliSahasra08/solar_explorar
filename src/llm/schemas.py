"""Pydantic schemas for structured LangChain RAG outputs and citations."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Citation(BaseModel):
    """Reference to a specific retrieved chunk supporting a claim in the answer.

    Note: Model-supplied ``source`` and ``page`` values are treated as untrusted
    hints; the downstream chain validates ``chunk_id`` against the retrieved chunks
    and enriches ``source`` and ``page`` from authoritative chunk metadata.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(
        ...,
        description=(
            "Exact chunk_id copied verbatim from a supplied context block "
            "(for example, 'id_42'). Must not be blank."
        ),
    )
    source: str = Field(
        default="Unknown",
        description="Source filename from the cited context block.",
    )
    page: int | None = Field(
        default=None,
        description="1-based page number from the cited context block, or null if unavailable.",
    )

    @field_validator("chunk_id")
    @classmethod
    def _validate_non_blank_chunk_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Citation chunk_id must not be blank.")
        return cleaned

    @field_validator("source")
    @classmethod
    def _normalize_source(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned if cleaned else "Unknown"


class StructuredRAGAnswer(BaseModel):
    """Structured LLM response grounded exclusively in retrieved context."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        ...,
        description=(
            "Accurate, concise answer grounded solely in the supplied context blocks. "
            "If the context is insufficient, explicitly abstain."
        ),
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description=(
            "List of context chunk citations supporting the answer. "
            "Must be empty when abstaining."
        ),
    )
    is_answerable: bool = Field(
        ...,
        description=(
            "True only when the supplied context sufficiently answers the question; "
            "False when the model abstains."
        ),
    )

    @field_validator("answer")
    @classmethod
    def _validate_non_blank_answer(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("StructuredRAGAnswer.answer must not be blank.")
        return cleaned


class RAGChainOutput(BaseModel):
    """Application-level output returned by the planned LCEL RAG chain."""

    model_config = ConfigDict(extra="forbid")

    structured_answer: StructuredRAGAnswer = Field(
        ...,
        description="Validated structured answer with chunk citations enriched from retrieval.",
    )
    retrieved_chunks: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Original retrieved and reranked chunk dictionaries used for generation.",
    )
    provider: str = Field(..., min_length=1, description="LLM provider identifier.")
    model: str = Field(..., min_length=1, description="LLM model identifier.")
