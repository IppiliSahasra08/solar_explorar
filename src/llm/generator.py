"""LangChain-backed RAG generator preserving legacy string and structured APIs."""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import Settings, get_settings
from src.llm.chain import RAGChainError, StructuredOutputError, build_generation_chain
from src.llm.provider import get_chat_model
from src.llm.schemas import Citation, RAGChainOutput

EMPTY_CONTEXT_WARNING = (
    "⚠️ No relevant reference context was found in the database to answer this question."
)


def chunks_to_documents(
    retrieved_chunks: Sequence[Mapping[str, Any]],
) -> list[Document]:
    """Convert retrieved chunk dictionaries into LangChain Documents.

    Preserves input order, maps optional metadata safely without inventing chunk IDs
    or source filenames, and preserves legitimate falsy values such as page=0.
    """
    documents: list[Document] = []
    for chunk in retrieved_chunks:
        if not isinstance(chunk, Mapping):
            raise TypeError("Each retrieved chunk must be a mapping.")

        raw_text = chunk.get("text")
        page_content = str(raw_text) if raw_text is not None else ""

        raw_chunk_id = chunk.get("chunk_id")
        chunk_id = (
            str(raw_chunk_id).strip()
            if raw_chunk_id is not None and str(raw_chunk_id).strip()
            else None
        )

        raw_source = chunk.get("source")
        source = (
            str(raw_source).strip()
            if raw_source is not None and str(raw_source).strip()
            else "Unknown"
        )

        raw_page = chunk.get("page")
        if raw_page is None:
            page: Any = "N/A"
        elif isinstance(raw_page, str):
            cleaned_page = raw_page.strip()
            page = cleaned_page if cleaned_page else "N/A"
        else:
            page = raw_page

        metadata = {
            "chunk_id": chunk_id,
            "source": source,
            "page": page,
            "vector_distance": chunk.get("vector_distance"),
            "rerank_score": chunk.get("rerank_score"),
        }
        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents


def _format_citation(citation: Citation) -> str:
    """Format a validated citation in the legacy [Source: ..., Page: ...] style."""
    if citation.page is not None:
        return f"[Source: {citation.source}, Page: {citation.page}]"
    return f"[Source: {citation.source}]"


class SolarRAGGenerator:
    """Grounded RAG answer generator powered by LangChain provider and LCEL chain."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:
        """Initialize settings, LangChain chat model, and generation-only chain."""
        self.settings = settings if settings is not None else get_settings()
        self.llm = llm if llm is not None else get_chat_model(self.settings)
        self._generation_chain = build_generation_chain(
            llm=self.llm,
            settings=self.settings,
        )

    def generate_structured(
        self,
        question: str,
        retrieved_chunks: Sequence[Mapping[str, Any]],
    ) -> RAGChainOutput:
        """Generate a validated RAGChainOutput from pre-retrieved chunks without retrieval."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string.")
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be blank.")

        documents = chunks_to_documents(retrieved_chunks)
        return self._generation_chain.invoke(
            {"question": cleaned_question, "documents": documents}
        )

    def generate_answer(self, question: str, retrieved_chunks: list) -> str:
        """Generate a citation-grounded string response for legacy callers."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string.")
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be blank.")

        if not retrieved_chunks:
            return EMPTY_CONTEXT_WARNING

        try:
            result = self.generate_structured(cleaned_question, retrieved_chunks)
        except StructuredOutputError as exc:
            return f"❌ Structured Output Failure: {exc}"
        except RAGChainError as exc:
            return f"❌ LLM Execution Failure: {exc}"

        structured = result.structured_answer
        if not structured.is_answerable or not structured.citations:
            return structured.answer

        formatted_citations = [_format_citation(c) for c in structured.citations]
        return f"{structured.answer}\n\nSources: {', '.join(formatted_citations)}"
