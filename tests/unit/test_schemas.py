"""Unit tests for Pydantic structured RAG output schemas."""

import pytest
from pydantic import ValidationError

from src.llm.schemas import Citation, RAGChainOutput, StructuredRAGAnswer


def test_valid_structured_answer_construction() -> None:
    citation = Citation(
        chunk_id=" id_42 ",
        source="Article-690-Photovoltaic-PV-System.pdf",
        page=5,
    )
    result = StructuredRAGAnswer(
        answer="Rapid shutdown reduces shock hazards for firefighters.",
        citations=[citation],
        is_answerable=True,
    )

    assert result.answer == "Rapid shutdown reduces shock hazards for firefighters."
    assert result.is_answerable is True
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == "id_42"
    assert result.citations[0].source == "Article-690-Photovoltaic-PV-System.pdf"
    assert result.citations[0].page == 5


def test_citation_accepts_none_page_and_defaults() -> None:
    citation = Citation(chunk_id="id_7", source="guide.pdf", page=None)
    assert citation.page is None
    assert citation.source == "guide.pdf"

    minimal = Citation(chunk_id="id_8")
    assert minimal.source == "Unknown"
    assert minimal.page is None


def test_missing_required_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        Citation()  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        StructuredRAGAnswer(answer="Only answer provided")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        StructuredRAGAnswer(is_answerable=False)  # type: ignore[call-arg]


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_blank_answer_rejected(blank: str) -> None:
    with pytest.raises(ValidationError, match="answer must not be blank"):
        StructuredRAGAnswer(
            answer=blank,
            citations=[],
            is_answerable=False,
        )


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_chunk_id_rejected(blank: str) -> None:
    with pytest.raises(ValidationError, match="chunk_id must not be blank"):
        Citation(chunk_id=blank, source="doc.pdf", page=1)


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        Citation(chunk_id="id_1", source="doc.pdf", page=1, rerank_score=0.9)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        StructuredRAGAnswer(
            answer="Some grounded answer.",
            citations=[],
            is_answerable=True,
            extra_field="unexpected",  # type: ignore[call-arg]
        )


def test_rag_chain_output_composition() -> None:
    structured = StructuredRAGAnswer(
        answer="I cannot find the answer in the provided documents.",
        citations=[],
        is_answerable=False,
    )
    output = RAGChainOutput(
        structured_answer=structured,
        retrieved_chunks=[{"chunk_id": "id_1", "text": "irrelevant", "source": "a.pdf", "page": 1}],
        provider="gemini",
        model="gemini-2.5-flash",
    )

    assert output.structured_answer.is_answerable is False
    assert output.provider == "gemini"
    assert output.model == "gemini-2.5-flash"
    assert len(output.retrieved_chunks) == 1
