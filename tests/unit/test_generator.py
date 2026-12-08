"""Unit tests for the refactored LangChain-backed SolarRAGGenerator."""

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from src.config import Settings
from src.llm.chain import ABSTENTION_ANSWER
from src.llm.generator import (
    EMPTY_CONTEXT_WARNING,
    SolarRAGGenerator,
    chunks_to_documents,
)
from src.llm.provider import ConfigurationError
from src.llm.schemas import Citation, RAGChainOutput, StructuredRAGAnswer


class FakeStructuredChatModel:
    """Offline chat-model double implementing with_structured_output."""

    def __init__(
        self,
        response: Any = None,
        error: Exception | None = None,
        model: str = "gemini-2.5-flash",
    ) -> None:
        self.model = model
        self._llm_type = "chat-google-generative-ai"
        self.response = response
        self.error = error
        self.invocations: list[Any] = []

    def with_structured_output(self, schema: Any) -> RunnableLambda:
        def _call(prompt_value: Any) -> Any:
            self.invocations.append(prompt_value)
            if self.error is not None:
                raise self.error
            return self.response

        return RunnableLambda(_call)


def _sample_chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "id_10",
            "text": "PV system circuits on buildings shall include a rapid shutdown function.",
            "source": "Article-690-Photovoltaic-PV-System.pdf",
            "page": 8,
            "vector_distance": 0.12,
            "rerank_score": 6.8,
        },
        {
            "chunk_id": "id_20",
            "text": "Cover guidance for permitting solar installations.",
            "source": "20190226-Solar_Permitting_Guidebook_4th_Edition.pdf",
            "page": 0,
            "vector_distance": 0.21,
            "rerank_score": 4.1,
        },
    ]


def test_constructor_accepts_injected_llm_without_network_or_factory_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_spy = MagicMock()
    monkeypatch.setattr("src.llm.generator.get_chat_model", factory_spy)

    fake_llm = FakeStructuredChatModel()
    settings = Settings(_env_file=None)
    generator = SolarRAGGenerator(settings=settings, llm=fake_llm)

    assert generator.llm is fake_llm
    assert generator.settings is settings
    factory_spy.assert_not_called()
    assert fake_llm.invocations == []


def test_constructor_uses_get_chat_model_when_llm_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_llm = FakeStructuredChatModel()
    factory_mock = MagicMock(return_value=fake_llm)
    monkeypatch.setattr("src.llm.generator.get_chat_model", factory_mock)

    settings = Settings(_env_file=None, gemini_api_key="dummy-key")
    generator = SolarRAGGenerator(settings=settings)

    factory_mock.assert_called_once_with(settings)
    assert generator.llm is fake_llm


def test_constructor_raises_configuration_error_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = Settings(_env_file=None, gemini_api_key=None, google_api_key=None)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        SolarRAGGenerator(settings=settings)


def test_chunks_to_documents_preserves_order_metadata_and_zero_page() -> None:
    chunks = [
        {
            "chunk_id": "id_first",
            "text": "First text",
            "source": "doc_a.pdf",
            "page": 0,
            "vector_distance": 0.11,
            "rerank_score": 5.5,
        },
        {
            "text": "Missing optional metadata",
            "source": None,
            "page": "  ",
        },
    ]

    docs = chunks_to_documents(chunks)

    assert len(docs) == 2
    assert docs[0].page_content == "First text"
    assert docs[0].metadata == {
        "chunk_id": "id_first",
        "source": "doc_a.pdf",
        "page": 0,
        "vector_distance": 0.11,
        "rerank_score": 5.5,
    }
    assert docs[1].page_content == "Missing optional metadata"
    assert docs[1].metadata == {
        "chunk_id": None,
        "source": "Unknown",
        "page": "N/A",
        "vector_distance": None,
        "rerank_score": None,
    }


def test_generate_structured_converts_chunks_and_does_not_retrieve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.retrieval.vector_store.SolarVectorStore",
        MagicMock(side_effect=AssertionError("SolarVectorStore must not be called")),
    )
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="PV circuits on buildings require rapid shutdown.",
            citations=[Citation(chunk_id="id_10", source="fake.pdf", page=999)],
            is_answerable=True,
        ),
        model="gemini-2.5-flash",
    )
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-2.5-flash")
    generator = SolarRAGGenerator(settings=settings, llm=fake_llm)

    chunks = _sample_chunks()
    result = generator.generate_structured("What is required for PV circuits?", chunks)

    assert isinstance(result, RAGChainOutput)
    assert len(fake_llm.invocations) == 1
    assert [c["chunk_id"] for c in result.retrieved_chunks] == ["id_10", "id_20"]
    assert result.structured_answer.citations == [
        Citation(
            chunk_id="id_10",
            source="Article-690-Photovoltaic-PV-System.pdf",
            page=8,
        )
    ]
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"


def test_generate_structured_empty_chunks_abstains_without_llm_call() -> None:
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Should not be called.",
            citations=[],
            is_answerable=True,
        )
    )
    generator = SolarRAGGenerator(settings=Settings(_env_file=None), llm=fake_llm)

    result = generator.generate_structured("What is rapid shutdown?", [])

    assert fake_llm.invocations == []
    assert result.structured_answer.is_answerable is False
    assert result.structured_answer.citations == []
    assert result.structured_answer.answer == ABSTENTION_ANSWER
    assert result.retrieved_chunks == []


def test_generate_answer_empty_chunks_preserves_legacy_warning_without_llm_call() -> None:
    fake_llm = FakeStructuredChatModel()
    generator = SolarRAGGenerator(settings=Settings(_env_file=None), llm=fake_llm)

    answer = generator.generate_answer("What is rapid shutdown?", [])

    assert answer == EMPTY_CONTEXT_WARNING
    assert fake_llm.invocations == []


def test_generate_answer_renders_trusted_citations_and_filters_hallucinations() -> None:
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Rapid shutdown is required for PV circuits on buildings.",
            citations=[
                Citation(chunk_id="id_hallucinated", source="invented.pdf", page=999),
                Citation(chunk_id="id_10", source="spoofed.pdf", page=404),
                Citation(chunk_id="id_20", source="spoofed2.pdf", page=123),
            ],
            is_answerable=True,
        )
    )
    generator = SolarRAGGenerator(settings=Settings(_env_file=None), llm=fake_llm)

    answer = generator.generate_answer(
        question="What does Article 690 require?",
        retrieved_chunks=_sample_chunks(),
    )

    assert isinstance(answer, str)
    assert "Rapid shutdown is required for PV circuits on buildings." in answer
    assert "[Source: Article-690-Photovoltaic-PV-System.pdf, Page: 8]" in answer
    assert "[Source: 20190226-Solar_Permitting_Guidebook_4th_Edition.pdf, Page: 0]" in answer
    assert "invented.pdf" not in answer
    assert "spoofed.pdf" not in answer
    assert "999" not in answer


def test_generate_answer_unanswerable_contains_no_citations() -> None:
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="I cannot find the answer in the provided documents.",
            citations=[Citation(chunk_id="id_10", source="Article-690.pdf", page=8)],
            is_answerable=False,
        )
    )
    generator = SolarRAGGenerator(settings=Settings(_env_file=None), llm=fake_llm)

    answer = generator.generate_answer("Unanswerable question?", _sample_chunks())

    assert answer == "I cannot find the answer in the provided documents."
    assert "[Source:" not in answer
    assert "Sources:" not in answer


def test_generate_answer_sanitizes_provider_and_structured_output_failures() -> None:
    provider_err_llm = FakeStructuredChatModel(
        error=RuntimeError("Upstream error with API key AIzaSySecretDoNotLeak")
    )
    gen_provider_err = SolarRAGGenerator(
        settings=Settings(_env_file=None), llm=provider_err_llm
    )
    provider_msg = gen_provider_err.generate_answer("Question?", _sample_chunks())
    assert provider_msg.startswith("❌ LLM Execution Failure:")
    assert "AIzaSySecretDoNotLeak" not in provider_msg

    for exc in (
        OutputParserException("Bad JSON payload with secret=xyz"),
        ValidationError.from_exception_data(
            "StructuredRAGAnswer",
            [{"type": "missing", "loc": ("answer",), "input": {}}],
        ),
        json.JSONDecodeError("Expecting value", "{", 0),
    ):
        parse_err_llm = FakeStructuredChatModel(error=exc)
        gen_parse_err = SolarRAGGenerator(
            settings=Settings(_env_file=None), llm=parse_err_llm
        )
        parse_msg = gen_parse_err.generate_answer("Question?", _sample_chunks())
        assert parse_msg.startswith("❌ Structured Output Failure:")
        assert "secret=xyz" not in parse_msg


@pytest.mark.parametrize(
    ("bad_question", "expected_exc"),
    [
        ("", ValueError),
        ("   ", ValueError),
        (123, TypeError),
        (None, TypeError),
    ],
)
def test_invalid_questions_consistent_across_generate_methods(
    bad_question: Any,
    expected_exc: type[Exception],
) -> None:
    generator = SolarRAGGenerator(
        settings=Settings(_env_file=None),
        llm=FakeStructuredChatModel(),
    )

    with pytest.raises(expected_exc):
        generator.generate_structured(bad_question, _sample_chunks())

    with pytest.raises(expected_exc):
        generator.generate_answer(bad_question, _sample_chunks())
