"""LangChain BaseRetriever adapter wrapping SolarVectorStore without altering retrieval."""

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from src.config import Settings, get_settings


class SolarRerankingRetriever(BaseRetriever):
    """Synchronous LangChain retriever delegating directly to SolarVectorStore."""

    vector_store: Any = Field(
        ...,
        description="Existing SolarVectorStore instance providing retrieve_and_rerank().",
    )
    top_k_vector: int | None = Field(
        default=None,
        ge=1,
        description="Stage-1 ChromaDB candidate count (defaults to Settings.top_k_vector).",
    )
    final_top_n: int | None = Field(
        default=None,
        ge=1,
        description="Stage-2 cross-encoder reranked count (defaults to Settings.final_top_n).",
    )
    settings: Settings | None = Field(
        default=None,
        exclude=True,
        description="Optional Settings override used to resolve retrieval counts.",
    )

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        if self.top_k_vector is None or self.final_top_n is None:
            resolved_settings = self.settings if self.settings is not None else get_settings()
            if self.top_k_vector is None:
                self.top_k_vector = resolved_settings.top_k_vector
            if self.final_top_n is None:
                self.final_top_n = resolved_settings.final_top_n

        if self.final_top_n > self.top_k_vector:
            raise ValueError(
                f"final_top_n ({self.final_top_n}) cannot exceed top_k_vector ({self.top_k_vector})."
            )

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """Delegate retrieval and reranking to SolarVectorStore and map to Documents."""
        chunks = self.vector_store.retrieve_and_rerank(
            question=query,
            top_k_vector=self.top_k_vector,
            final_top_n=self.final_top_n,
        )

        documents: list[Document] = []
        for chunk in chunks:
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
