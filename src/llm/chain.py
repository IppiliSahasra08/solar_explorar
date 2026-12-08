"""LCEL RAG chain orchestration, citation validation, and metadata enrichment."""

import json
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from pydantic import ValidationError

from src.config import Settings
from src.llm.prompts import RAG_CHAT_PROMPT, format_context_blocks
from src.llm.schemas import Citation, RAGChainOutput, StructuredRAGAnswer

ABSTENTION_ANSWER = "I cannot find the answer in the provided documents."

logger = logging.getLogger(__name__)

_SENSITIVE_LOG_PATTERN = re.compile(
    r"("
    r"AIza[0-9A-Za-z_\-]{8,}"
    r"|sk-[0-9A-Za-z_\-]{8,}"
    r"|Bearer\s+\S+"
    r"|authorization\s*:"
    r"|x-goog-api-key"
    r"|x-api-key"
    r"|(?:api[_-]?key|token|secret|password)\s*[=:]\s*\S+"
    r"|===\s*RETRIEVED CONTEXT\s*==="
    r"|===\s*USER QUESTION\s*==="
    r"|---\s*DOCUMENT\s+\d+\s*---"
    r"|systemInstruction"
    r"|\"contents\"\s*:"
    r")",
    re.IGNORECASE,
)


def _sanitize_error_message(raw_message: Any) -> str | None:
    """Return a single-line bounded error message only if it contains no sensitive data."""
    if not isinstance(raw_message, str):
        return None
    collapsed = " ".join(raw_message.split())
    if not collapsed:
        return None
    if _SENSITIVE_LOG_PATTERN.search(collapsed):
        return None
    return collapsed[:300]


def _extract_provider_diagnostics(
    exc: BaseException,
    provider_name: str,
) -> dict[str, Any]:
    """Safely extract structured diagnostic metadata across an exception chain."""
    exception_class = type(exc).__name__
    cause_class: str | None = None
    error_code: int | None = None
    google_status: str | None = None
    safe_message: str | None = None

    seen_ids: set[int] = set()
    queue: list[BaseException] = [exc]
    depth = 0

    while queue and depth < 8:
        current = queue.pop(0)
        obj_id = id(current)
        if obj_id in seen_ids:
            continue
        seen_ids.add(obj_id)
        depth += 1

        if current is not exc and cause_class is None:
            cause_class = type(current).__name__

        if error_code is None:
            for attr in ("code", "status_code"):
                candidate = getattr(current, attr, None)
                if isinstance(candidate, int) and not isinstance(candidate, bool):
                    error_code = candidate
                    break

        if google_status is None:
            candidate_status = getattr(current, "status", None)
            if isinstance(candidate_status, str):
                cleaned_status = candidate_status.strip()
                if cleaned_status and len(cleaned_status) <= 64:
                    google_status = cleaned_status

        if safe_message is None:
            candidate_msg = getattr(current, "message", None)
            safe_message = _sanitize_error_message(candidate_msg)

        for linked in (current.__cause__, current.__context__):
            if linked is not None and id(linked) not in seen_ids:
                queue.append(linked)

    diagnostics: dict[str, Any] = {
        "provider": provider_name,
        "exception_class": exception_class,
    }
    if cause_class is not None:
        diagnostics["cause_class"] = cause_class
    if error_code is not None:
        diagnostics["error_code"] = error_code
    if google_status is not None:
        diagnostics["google_status"] = google_status
    if safe_message is not None:
        diagnostics["message"] = safe_message
    return diagnostics


class RAGChainError(RuntimeError):
    """Base error raised when RAG chain orchestration fails safely."""


class StructuredOutputError(RAGChainError):
    """Raised when the LLM returns an unparseable or invalid structured payload."""


def _parse_page(raw_page: Any) -> int | None:
    """Convert integer or integer-like strings to int; convert N/A/blank/invalid to None."""
    if raw_page is None or isinstance(raw_page, bool):
        return None
    if isinstance(raw_page, int):
        return raw_page
    if isinstance(raw_page, str):
        cleaned = raw_page.strip()
        if not cleaned or cleaned.upper() == "N/A":
            return None
        try:
            return int(cleaned)
        except ValueError:
            return None
    return None


def _normalize_source(raw_source: Any) -> str:
    """Return a clean source name without fabricating missing values."""
    if raw_source is None:
        return "Unknown"
    cleaned = str(raw_source).strip()
    return cleaned if cleaned else "Unknown"


def _documents_to_chunk_dicts(documents: Sequence[Document]) -> list[dict[str, Any]]:
    """Convert LangChain Documents back into chunk dictionaries preserving order & scores."""
    chunks: list[dict[str, Any]] = []
    for doc in documents:
        meta = doc.metadata or {}
        chunks.append(
            {
                "chunk_id": meta.get("chunk_id"),
                "text": doc.page_content,
                "source": _normalize_source(meta.get("source")),
                "page": meta.get("page", "N/A"),
                "vector_distance": meta.get("vector_distance"),
                "rerank_score": meta.get("rerank_score"),
            }
        )
    return chunks


def validate_and_enrich_citations(
    structured_answer: StructuredRAGAnswer,
    retrieved_documents: Sequence[Document],
) -> StructuredRAGAnswer:
    """Validate citations against retrieved documents and enrich source/page metadata.

    Rules enforced:
    - Only chunk_id values present in retrieved_documents are retained.
    - source and page are always overwritten from retrieved document metadata.
    - Duplicate chunk_id citations are removed while preserving order.
    - If is_answerable is False, citations are cleared.
    - If is_answerable is True but zero valid citations remain, downgrade to safe
      explicit abstention (is_answerable=False, citations=[]) rather than accepting
      an ungrounded answer.
    """
    if not structured_answer.is_answerable:
        return StructuredRAGAnswer(
            answer=structured_answer.answer,
            citations=[],
            is_answerable=False,
        )

    doc_lookup: dict[str, dict[str, Any]] = {}
    for doc in retrieved_documents:
        meta = doc.metadata or {}
        raw_id = meta.get("chunk_id")
        if raw_id is None:
            continue
        chunk_id = str(raw_id).strip()
        if chunk_id and chunk_id not in doc_lookup:
            doc_lookup[chunk_id] = meta

    validated_citations: list[Citation] = []
    seen_ids: set[str] = set()

    for citation in structured_answer.citations:
        cid = citation.chunk_id.strip()
        if cid in seen_ids or cid not in doc_lookup:
            continue
        seen_ids.add(cid)
        meta = doc_lookup[cid]
        validated_citations.append(
            Citation(
                chunk_id=cid,
                source=_normalize_source(meta.get("source")),
                page=_parse_page(meta.get("page")),
            )
        )

    if not validated_citations:
        return StructuredRAGAnswer(
            answer=ABSTENTION_ANSWER,
            citations=[],
            is_answerable=False,
        )

    return StructuredRAGAnswer(
        answer=structured_answer.answer,
        citations=validated_citations,
        is_answerable=True,
    )


def _normalize_question_input(payload: str | Mapping[str, Any]) -> str:
    """Normalize string or dict input to a non-empty question string."""
    if isinstance(payload, str):
        question = payload.strip()
    elif isinstance(payload, Mapping):
        raw_question = payload.get("question")
        if not isinstance(raw_question, str):
            raise TypeError(
                "Chain mapping input must contain a string 'question' field."
            )
        question = raw_question.strip()
    else:
        raise TypeError(
            "Chain input must be a question string or mapping containing 'question'."
        )

    if not question:
        raise ValueError("Question must not be blank.")
    return question


def _infer_provider_from_llm(llm: BaseChatModel | Any) -> str | None:
    """Identify known provider name from an LLM instance without touching Settings."""
    explicit_provider = getattr(llm, "provider", None)
    if isinstance(explicit_provider, str) and explicit_provider.strip():
        return explicit_provider.strip().lower()

    cls_name = type(llm).__name__.lower()
    raw_type = getattr(llm, "_llm_type", None)
    llm_type = raw_type.strip().lower() if isinstance(raw_type, str) else ""

    for signal in (cls_name, llm_type):
        if "google" in signal or "gemini" in signal:
            return "gemini"
        if "openai" in signal:
            return "openai"
        if "anthropic" in signal or "claude" in signal:
            return "anthropic"

    return None


def _infer_model_from_llm(llm: BaseChatModel | Any) -> str | None:
    """Identify non-empty model string from an LLM instance without touching Settings."""
    for attr in ("model", "model_name"):
        candidate = getattr(llm, attr, None)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _resolve_provider_and_model(
    llm: BaseChatModel | Any,
    settings: Settings | None = None,
) -> tuple[str, str]:
    """Resolve provider and model metadata for RAGChainOutput.

    Precedence rule:
    1. Inspect the actual injected LLM instance first (without loading Settings or .env).
    2. Use explicit `settings` only to fill missing metadata when consistent with the
       detected LLM instance (never overwrite actual instance metadata, and never load
       default Settings() to guess metadata for an unknown LLM).
    3. Default any metadata that cannot be reliably determined to `"unknown"`.
    """
    instance_provider = _infer_provider_from_llm(llm)
    instance_model = _infer_model_from_llm(llm)

    if settings is None:
        return (
            instance_provider or "unknown",
            instance_model or "unknown",
        )

    provider = instance_provider or settings.llm_provider
    if instance_model is not None:
        model = instance_model
    elif instance_provider is None or instance_provider == settings.llm_provider:
        model = settings.llm_model
    else:
        # Settings contradicts the detected LLM provider; do not apply mismatched model name.
        model = "unknown"

    return provider, model


def build_generation_chain(
    llm: BaseChatModel | Any,
    settings: Settings | None = None,
) -> Runnable[Mapping[str, Any], RAGChainOutput]:
    """Build a generation-only LCEL chain from pre-retrieved Documents.

    Expects an input mapping ``{"question": str, "documents": Sequence[Document]}``
    and never performs retrieval itself.
    """
    provider_name, model_name = _resolve_provider_and_model(llm, settings=settings)
    structured_llm = llm.with_structured_output(StructuredRAGAnswer)
    prompt_and_llm = RAG_CHAT_PROMPT | structured_llm

    def _generate_and_validate(state: Mapping[str, Any]) -> RAGChainOutput:
        if not isinstance(state, Mapping):
            raise TypeError(
                "Generation chain input must be a mapping containing 'question' and 'documents'."
            )

        question = _normalize_question_input(state)
        raw_documents = state.get("documents", [])
        if raw_documents is None:
            documents: list[Document] = []
        elif isinstance(raw_documents, Sequence) and not isinstance(
            raw_documents, (str, bytes)
        ):
            documents = list(raw_documents)
            if not all(isinstance(doc, Document) for doc in documents):
                raise TypeError("All items in 'documents' must be Document instances.")
        else:
            raise TypeError("'documents' must be a sequence of Document instances.")

        chunk_dicts = _documents_to_chunk_dicts(documents)

        if not documents:
            return RAGChainOutput(
                structured_answer=StructuredRAGAnswer(
                    answer=ABSTENTION_ANSWER,
                    citations=[],
                    is_answerable=False,
                ),
                retrieved_chunks=[],
                provider=provider_name,
                model=model_name,
            )

        context_str = format_context_blocks(chunk_dicts)

        try:
            raw_output = prompt_and_llm.invoke(
                {"context": context_str, "question": question}
            )
        except (OutputParserException, ValidationError, json.JSONDecodeError):
            raise StructuredOutputError(
                "LLM structured output could not be parsed or validated."
            ) from None
        except Exception as exc:  # noqa: BLE001 - sanitize provider/SDK errors to avoid leaking credentials
            exc_name = type(exc).__name__
            diagnostics = _extract_provider_diagnostics(exc, provider_name)
            summary_parts = [f"provider={provider_name}", f"exception={exc_name}"]
            if "cause_class" in diagnostics:
                summary_parts.append(f"cause={diagnostics['cause_class']}")
            if "error_code" in diagnostics:
                summary_parts.append(f"code={diagnostics['error_code']}")
            if "google_status" in diagnostics:
                summary_parts.append(f"status={diagnostics['google_status']}")
            if "message" in diagnostics:
                summary_parts.append(f"message={diagnostics['message']}")
            logger.error(
                "RAG provider error (%s)",
                " ".join(summary_parts),
                extra={"provider_diagnostics": diagnostics},
            )
            raise RAGChainError(
                f"RAG generation failed for provider '{provider_name}' ({exc_name})."
            ) from None

        if raw_output is None:
            raise StructuredOutputError(
                "LLM returned no structured output payload."
            )
        if isinstance(raw_output, StructuredRAGAnswer):
            parsed_answer = raw_output
        elif isinstance(raw_output, Mapping):
            try:
                parsed_answer = StructuredRAGAnswer.model_validate(raw_output)
            except ValidationError:
                raise StructuredOutputError(
                    "LLM structured output mapping failed schema validation."
                ) from None
        else:
            raise StructuredOutputError(
                "LLM returned an unexpected structured output type."
            )

        validated = validate_and_enrich_citations(parsed_answer, documents)
        return RAGChainOutput(
            structured_answer=validated,
            retrieved_chunks=chunk_dicts,
            provider=provider_name,
            model=model_name,
        )

    return RunnableLambda(_generate_and_validate)


def build_rag_chain(
    retriever: BaseRetriever | Runnable[str, list[Document]],
    llm: BaseChatModel | Any,
    settings: Settings | None = None,
) -> Runnable[str | Mapping[str, Any], RAGChainOutput]:
    """Build an LCEL RAG chain that retrieves once and returns validated RAGChainOutput."""
    generation_chain = build_generation_chain(llm=llm, settings=settings)

    return (
        RunnableLambda(_normalize_question_input)
        | RunnableParallel(
            question=RunnablePassthrough(),
            documents=retriever,
        )
        | generation_chain
    )
