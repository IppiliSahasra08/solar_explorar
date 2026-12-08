"""Unit tests for SolarRerankingRetriever LangChain adapter."""

from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from src.config import Settings
from src.retrieval.retriever import SolarRerankingRetriever


def test_retriever_delegates_to_retrieve_and_rerank_with_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TOP_K_VECTOR", raising=False)
    monkeypatch.delenv("FINAL_TOP_N", raising=False)

    mock_store = MagicMock()
    mock_store.retrieve_and_rerank.return_value = [
        {
            "chunk_id": "id_10",
            "text": "Rapid shutdown initiates within 30 seconds.",
            "source": "Article-690-Photovoltaic-PV-System.pdf",
            "page": 8,
            "vector_distance": 0.14,
            "rerank_score": 5.2,
        },
        {
            "chunk_id": "id_22",
            "text": "Controlled conductors outside the array boundary.",
            "source": "20190226-Solar_Permitting_Guidebook_4th_Edition.pdf",
            "page": 41,
            "vector_distance": 0.19,
            "rerank_score": 3.7,
        },
    ]

    retriever = SolarRerankingRetriever(vector_store=mock_store)
    docs = retriever.invoke("What is rapid shutdown?")

    mock_store.retrieve_and_rerank.assert_called_once_with(
        question="What is rapid shutdown?",
        top_k_vector=20,
        final_top_n=5,
    )
    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)
    assert [d.metadata["chunk_id"] for d in docs] == ["id_10", "id_22"]
    assert docs[0].page_content == "Rapid shutdown initiates within 30 seconds."
    assert docs[0].metadata == {
        "chunk_id": "id_10",
        "source": "Article-690-Photovoltaic-PV-System.pdf",
        "page": 8,
        "vector_distance": 0.14,
        "rerank_score": 5.2,
    }
    assert docs[1].metadata["rerank_score"] == 3.7


def test_retriever_reads_settings_and_explicit_overrides() -> None:
    custom_settings = Settings(_env_file=None, top_k_vector=30, final_top_n=7)
    mock_store = MagicMock()
    mock_store.retrieve_and_rerank.return_value = []

    retriever_from_settings = SolarRerankingRetriever(
        vector_store=mock_store,
        settings=custom_settings,
    )
    retriever_from_settings.invoke("query one")
    mock_store.retrieve_and_rerank.assert_called_once_with(
        question="query one",
        top_k_vector=30,
        final_top_n=7,
    )

    mock_store.reset_mock()
    retriever_explicit = SolarRerankingRetriever(
        vector_store=mock_store,
        settings=custom_settings,
        top_k_vector=12,
        final_top_n=3,
    )
    retriever_explicit.invoke("query two")
    mock_store.retrieve_and_rerank.assert_called_once_with(
        question="query two",
        top_k_vector=12,
        final_top_n=3,
    )


def test_retriever_handles_missing_metadata_and_preserves_order() -> None:
    mock_store = MagicMock()
    mock_store.retrieve_and_rerank.return_value = [
        {"chunk_id": "id_first", "text": "First"},
        {"chunk_id": "id_second", "text": "Second", "source": "doc.pdf", "page": "N/A"},
    ]

    retriever = SolarRerankingRetriever(
        vector_store=mock_store,
        top_k_vector=10,
        final_top_n=2,
    )
    docs = retriever.invoke("order check")

    assert mock_store.retrieve_and_rerank.call_count == 1
    assert [d.metadata["chunk_id"] for d in docs] == ["id_first", "id_second"]
    assert docs[0].metadata == {
        "chunk_id": "id_first",
        "source": "Unknown",
        "page": "N/A",
        "vector_distance": None,
        "rerank_score": None,
    }
    assert docs[1].metadata["source"] == "doc.pdf"
    assert docs[1].metadata["page"] == "N/A"


def test_retriever_normalizes_none_and_blank_metadata_preserving_order() -> None:
    mock_store = MagicMock()
    mock_store.retrieve_and_rerank.return_value = [
        {
            "chunk_id": " id_a ",
            "text": "First chunk",
            "source": None,
            "page": None,
            "vector_distance": 0.11,
            "rerank_score": 4.5,
        },
        {
            "chunk_id": "   ",
            "text": "Second chunk",
            "source": "   ",
            "page": "  ",
            "vector_distance": 0.22,
            "rerank_score": 2.1,
        },
        {
            "chunk_id": "id_c",
            "text": "Third chunk",
            "source": "  guide.pdf ",
            "page": 0,
            "vector_distance": 0.33,
            "rerank_score": 1.0,
        },
    ]

    retriever = SolarRerankingRetriever(
        vector_store=mock_store,
        top_k_vector=15,
        final_top_n=3,
    )
    docs = retriever.invoke("metadata check")

    mock_store.retrieve_and_rerank.assert_called_once_with(
        question="metadata check",
        top_k_vector=15,
        final_top_n=3,
    )
    assert [d.page_content for d in docs] == [
        "First chunk",
        "Second chunk",
        "Third chunk",
    ]
    assert docs[0].metadata == {
        "chunk_id": "id_a",
        "source": "Unknown",
        "page": "N/A",
        "vector_distance": 0.11,
        "rerank_score": 4.5,
    }
    assert docs[1].metadata == {
        "chunk_id": None,
        "source": "Unknown",
        "page": "N/A",
        "vector_distance": 0.22,
        "rerank_score": 2.1,
    }
    assert docs[2].metadata == {
        "chunk_id": "id_c",
        "source": "guide.pdf",
        "page": 0,
        "vector_distance": 0.33,
        "rerank_score": 1.0,
    }


def test_retriever_rejects_final_top_n_exceeding_top_k_vector() -> None:
    with pytest.raises(ValueError, match="final_top_n"):
        SolarRerankingRetriever(
            vector_store=MagicMock(),
            top_k_vector=4,
            final_top_n=6,
        )
