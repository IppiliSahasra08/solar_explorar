"""Unit tests for the LCEL RAG chain and citation validation/enrichment."""

import json
import logging
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from pydantic import Field, ValidationError

from src.config import Settings
from src.llm.chain import (
    ABSTENTION_ANSWER,
    RAGChainError,
    StructuredOutputError,
    build_generation_chain,
    build_rag_chain,
    validate_and_enrich_citations,
)
from src.llm.schemas import Citation, RAGChainOutput, StructuredRAGAnswer
from src.retrieval.retriever import SolarRerankingRetriever


class FakeCountingRetriever(BaseRetriever):
    """Test retriever recording invocations and returning predefined Documents."""

    docs: list[Document] = Field(default_factory=list)
    calls: list[str] = Field(default_factory=list)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        self.calls.append(query)
        return list(self.docs)


class FakeStructuredChatModel:
    """Minimal chat-model test double implementing with_structured_output."""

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
        self.schema_arg: Any = None

    def with_structured_output(self, schema: Any) -> RunnableLambda:
        self.schema_arg = schema

        def _call(prompt_value: Any) -> Any:
            self.invocations.append(prompt_value)
            if self.error is not None:
                raise self.error
            return self.response

        return RunnableLambda(_call)


def _sample_docs() -> list[Document]:
    return [
        Document(
            page_content="DC Combiners combine two or more dc circuit inputs into one dc output.",
            metadata={
                "chunk_id": "id_1",
                "source": "Article-690-Photovoltaic-PV-System.pdf",
                "page": "4",
                "vector_distance": 0.12,
                "rerank_score": 6.4,
            },
        ),
        Document(
            page_content="Rapid shutdown limits shock hazard for emergency responders.",
            metadata={
                "chunk_id": "id_2",
                "source": "20190226-Solar_Permitting_Guidebook_4th_Edition.pdf",
                "page": "N/A",
                "vector_distance": 0.18,
                "rerank_score": 4.9,
            },
        ),
    ]


def test_chain_retrieves_once_passes_prompt_and_enriches_citations() -> None:
    docs = _sample_docs()
    retriever = FakeCountingRetriever(docs=docs)
    fake_answer = StructuredRAGAnswer(
        answer="A DC Combiner combines two or more DC inputs into one DC output.",
        citations=[
            # Model provides fabricated source/page -> must be overwritten from retrieved metadata
            Citation(chunk_id="id_1", source="FABRICATED.pdf", page=999),
        ],
        is_answerable=True,
    )
    fake_llm = FakeStructuredChatModel(response=fake_answer, model="gemini-2.5-flash")
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-2.5-flash")

    chain = build_rag_chain(retriever=retriever, llm=fake_llm, settings=settings)
    result = chain.invoke("What is a DC Combiner?")

    assert isinstance(result, RAGChainOutput)
    assert fake_llm.schema_arg is StructuredRAGAnswer
    assert retriever.calls == ["What is a DC Combiner?"]
    assert len(fake_llm.invocations) == 1

    # Verify prompt contains retrieved context & question, and excludes scoring fields
    messages = fake_llm.invocations[0].to_messages()
    human_text = messages[1].content
    assert "Chunk ID: id_1" in human_text
    assert "DC Combiners combine two or more dc circuit inputs" in human_text
    assert "What is a DC Combiner?" in human_text
    assert "rerank_score" not in human_text

    # Enriched citation overrides fabricated source/page and coerces "4" -> 4
    assert result.structured_answer.is_answerable is True
    assert len(result.structured_answer.citations) == 1
    assert result.structured_answer.citations[0].chunk_id == "id_1"
    assert (
        result.structured_answer.citations[0].source
        == "Article-690-Photovoltaic-PV-System.pdf"
    )
    assert result.structured_answer.citations[0].page == 4

    # Preserved retrieved_chunks & configured model metadata
    assert len(result.retrieved_chunks) == 2
    assert result.retrieved_chunks[0]["rerank_score"] == 6.4
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"


def test_validate_citations_filters_hallucinations_duplicates_and_na_pages() -> None:
    docs = _sample_docs()
    raw = StructuredRAGAnswer(
        answer="Grounded summary across two sources.",
        citations=[
            Citation(chunk_id="id_999", source="fake.pdf", page=1),
            Citation(chunk_id="id_2", source="wrong.pdf", page=55),
            Citation(chunk_id="id_1", source="wrong2.pdf", page=77),
            Citation(chunk_id="id_2", source="dup.pdf", page=88),
        ],
        is_answerable=True,
    )

    validated = validate_and_enrich_citations(raw, docs)

    assert validated.is_answerable is True
    assert [c.chunk_id for c in validated.citations] == ["id_2", "id_1"]
    assert validated.citations[0].source == "20190226-Solar_Permitting_Guidebook_4th_Edition.pdf"
    assert validated.citations[0].page is None  # "N/A" -> None
    assert validated.citations[1].source == "Article-690-Photovoltaic-PV-System.pdf"
    assert validated.citations[1].page == 4  # "4" -> 4


def test_answerable_with_only_hallucinated_citations_downgrades_to_abstention() -> None:
    docs = _sample_docs()
    raw = StructuredRAGAnswer(
        answer="Unsubstantiated claim citing non-existent chunk.",
        citations=[Citation(chunk_id="id_missing", source="made_up.pdf", page=12)],
        is_answerable=True,
    )

    validated = validate_and_enrich_citations(raw, docs)

    assert validated.is_answerable is False
    assert validated.citations == []
    assert validated.answer == ABSTENTION_ANSWER


def test_empty_retrieval_does_not_invoke_llm() -> None:
    retriever = FakeCountingRetriever(docs=[])
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Should never be called.",
            citations=[],
            is_answerable=True,
        )
    )
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-2.5-flash")

    chain = build_rag_chain(retriever=retriever, llm=fake_llm, settings=settings)
    result = chain.invoke("Unmatched solar question")

    assert retriever.calls == ["Unmatched solar question"]
    assert fake_llm.invocations == []
    assert result.structured_answer.is_answerable is False
    assert result.structured_answer.citations == []
    assert result.structured_answer.answer == ABSTENTION_ANSWER
    assert result.retrieved_chunks == []


def test_unanswerable_output_clears_stray_citations() -> None:
    docs = _sample_docs()
    retriever = FakeCountingRetriever(docs=docs)
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="I cannot find the answer in the provided documents.",
            citations=[Citation(chunk_id="id_1", source="Article-690.pdf", page=4)],
            is_answerable=False,
        )
    )
    settings = Settings(_env_file=None)

    chain = build_rag_chain(retriever=retriever, llm=fake_llm, settings=settings)
    result = chain.invoke("What is the IQ8A degradation rate?")

    assert result.structured_answer.is_answerable is False
    assert result.structured_answer.citations == []
    assert "cannot find" in result.structured_answer.answer.lower()
    assert len(result.retrieved_chunks) == 2


def test_structured_output_parsing_failure_raises_sanitized_error() -> None:
    docs = _sample_docs()
    retriever = FakeCountingRetriever(docs=docs)
    fake_llm = FakeStructuredChatModel(response={"bad": "payload"})
    settings = Settings(_env_file=None)

    chain = build_rag_chain(retriever=retriever, llm=fake_llm, settings=settings)

    with pytest.raises(StructuredOutputError, match="validation"):
        chain.invoke("What is rapid shutdown?")


def test_llm_infrastructure_failure_does_not_fabricate_answer_or_leak_secrets() -> None:
    docs = _sample_docs()
    retriever = FakeCountingRetriever(docs=docs)
    fake_llm = FakeStructuredChatModel(
        error=RuntimeError("API failure with secret AIzaSyFakeKeyDoNotLeak")
    )
    settings = Settings(_env_file=None)

    chain = build_rag_chain(retriever=retriever, llm=fake_llm, settings=settings)

    with pytest.raises(RAGChainError) as exc_info:
        chain.invoke("What is rapid shutdown?")

    assert "AIzaSyFakeKeyDoNotLeak" not in str(exc_info.value)


def test_chain_handles_dict_input_and_infers_model_when_settings_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

    docs = _sample_docs()
    retriever = FakeCountingRetriever(docs=docs)
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Rapid shutdown protects firefighters.",
            citations=[Citation(chunk_id="id_2")],
            is_answerable=True,
        ),
        model="gemini-2.5-pro",
    )

    chain = build_rag_chain(retriever=retriever, llm=fake_llm)
    result = chain.invoke({"question": "Explain rapid shutdown"})

    assert retriever.calls == ["Explain rapid shutdown"]
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-pro"
    assert result.structured_answer.citations[0].page is None


class UnknownFakeChatModel(BaseChatModel):
    """Unknown BaseChatModel test double exposing no provider or model metadata."""

    structured_response: Any = None

    @property
    def _llm_type(self) -> str:
        return "custom-test-fake"

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        return RunnableLambda(lambda _pv: self.structured_response)


def test_end_to_end_retriever_adapter_with_chain_single_call() -> None:
    mock_store = MagicMock()
    mock_store.retrieve_and_rerank.return_value = [
        {
            "chunk_id": "id_55",
            "text": "Inverter output circuits must include an accessible disconnect.",
            "source": "Article-690-Photovoltaic-PV-System.pdf",
            "page": 11,
            "vector_distance": 0.10,
            "rerank_score": 7.1,
        },
        {
            "chunk_id": "id_66",
            "text": "Labeling requirements apply to disconnecting means.",
            "source": "20190226-Solar_Permitting_Guidebook_4th_Edition.pdf",
            "page": 29,
            "vector_distance": 0.16,
            "rerank_score": 5.3,
        },
    ]
    retriever = SolarRerankingRetriever(
        vector_store=mock_store,
        top_k_vector=20,
        final_top_n=5,
    )
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="An accessible disconnect is required on inverter output circuits.",
            citations=[Citation(chunk_id="id_55", source="spoofed.pdf", page=999)],
            is_answerable=True,
        ),
        model="gemini-2.5-flash",
    )
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-2.5-flash")

    chain = build_rag_chain(retriever=retriever, llm=fake_llm, settings=settings)
    result = chain.invoke("What disconnect is required for inverter output circuits?")

    assert mock_store.retrieve_and_rerank.call_count == 1
    mock_store.retrieve_and_rerank.assert_called_once_with(
        question="What disconnect is required for inverter output circuits?",
        top_k_vector=20,
        final_top_n=5,
    )
    assert len(fake_llm.invocations) == 1
    human_text = fake_llm.invocations[0].to_messages()[1].content
    assert "Chunk ID: id_55" in human_text
    assert "Chunk ID: id_66" in human_text
    assert result.structured_answer.citations == [
        Citation(
            chunk_id="id_55",
            source="Article-690-Photovoltaic-PV-System.pdf",
            page=11,
        )
    ]
    assert [c["chunk_id"] for c in result.retrieved_chunks] == ["id_55", "id_66"]


def test_end_to_end_chain_filters_mixed_hallucinated_and_duplicate_citations() -> None:
    docs = _sample_docs()
    retriever = FakeCountingRetriever(docs=docs)
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Combined facts from both chunks.",
            citations=[
                Citation(chunk_id="id_ghost", source="invented.pdf", page=1),
                Citation(chunk_id="id_2", source="wrong.pdf", page=123),
                Citation(chunk_id="id_1", source="wrong2.pdf", page=456),
                Citation(chunk_id="id_2", source="dup.pdf", page=789),
            ],
            is_answerable=True,
        )
    )
    chain = build_rag_chain(retriever=retriever, llm=fake_llm)
    result = chain.invoke("Summarize both rules")

    assert result.structured_answer.is_answerable is True
    assert [c.chunk_id for c in result.structured_answer.citations] == ["id_2", "id_1"]
    assert result.structured_answer.citations[0].page is None
    assert result.structured_answer.citations[1].page == 4


def test_end_to_end_chain_abstains_when_all_citations_hallucinated() -> None:
    docs = _sample_docs()
    retriever = FakeCountingRetriever(docs=docs)
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Fabricated claim backed only by nonexistent chunks.",
            citations=[
                Citation(chunk_id="id_fake_1", source="spoof.pdf", page=10),
                Citation(chunk_id="id_fake_2", source="spoof2.pdf", page=20),
            ],
            is_answerable=True,
        )
    )
    chain = build_rag_chain(retriever=retriever, llm=fake_llm)
    result = chain.invoke("Question with hallucinated citations")

    assert result.structured_answer.is_answerable is False
    assert result.structured_answer.citations == []
    assert result.structured_answer.answer == ABSTENTION_ANSWER
    assert len(result.retrieved_chunks) == 2


def test_structured_output_none_raises_structured_output_error() -> None:
    retriever = FakeCountingRetriever(docs=_sample_docs())
    fake_llm = FakeStructuredChatModel(response=None)
    chain = build_rag_chain(retriever=retriever, llm=fake_llm)

    with pytest.raises(StructuredOutputError, match="no structured output"):
        chain.invoke("What is rapid shutdown?")


@pytest.mark.parametrize(
    "exc",
    [
        OutputParserException("Invalid JSON from model"),
        ValidationError.from_exception_data(
            "StructuredRAGAnswer",
            [{"type": "missing", "loc": ("answer",), "input": {}}],
        ),
        json.JSONDecodeError("Expecting value", "{bad", 1),
    ],
)
def test_structured_output_exceptions_raise_structured_output_error(exc: Exception) -> None:
    retriever = FakeCountingRetriever(docs=_sample_docs())
    fake_llm = FakeStructuredChatModel(error=exc)
    chain = build_rag_chain(retriever=retriever, llm=fake_llm)

    with pytest.raises(StructuredOutputError):
        chain.invoke("What is rapid shutdown?")


def test_provider_failure_raises_rag_chain_error_and_sanitizes() -> None:
    retriever = FakeCountingRetriever(docs=_sample_docs())
    fake_llm = FakeStructuredChatModel(
        error=ConnectionError("Upstream failure token=super-secret-token-xyz")
    )
    chain = build_rag_chain(retriever=retriever, llm=fake_llm)

    with pytest.raises(RAGChainError) as exc_info:
        chain.invoke("What is rapid shutdown?")

    assert not isinstance(exc_info.value, StructuredOutputError)
    assert "super-secret-token-xyz" not in str(exc_info.value)
    assert "ConnectionError" in str(exc_info.value)


@pytest.mark.parametrize(
    ("raw_page", "raw_source", "expected_page", "expected_source"),
    [
        (True, None, None, "Unknown"),
        (False, "", None, "Unknown"),
        ("", "   ", None, "Unknown"),
        ("   ", "valid.pdf", None, "valid.pdf"),
        ("appendix", "guide.pdf", None, "guide.pdf"),
        (0, "cover.pdf", 0, "cover.pdf"),
    ],
)
def test_page_and_source_edge_cases_through_chain(
    raw_page: Any,
    raw_source: Any,
    expected_page: int | None,
    expected_source: str,
) -> None:
    doc = Document(
        page_content="Edge case document content.",
        metadata={"chunk_id": "id_edge", "source": raw_source, "page": raw_page},
    )
    retriever = FakeCountingRetriever(docs=[doc])
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Grounded answer.",
            citations=[Citation(chunk_id="id_edge", source="model_guess.pdf", page=99)],
            is_answerable=True,
        )
    )
    chain = build_rag_chain(retriever=retriever, llm=fake_llm)
    result = chain.invoke("Check edge case metadata")

    assert result.structured_answer.citations == [
        Citation(chunk_id="id_edge", source=expected_source, page=expected_page)
    ]


@pytest.mark.parametrize("bad_question", ["", "   "])
def test_blank_question_raises_value_error(bad_question: str) -> None:
    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=[]),
        llm=FakeStructuredChatModel(),
    )
    with pytest.raises(ValueError, match="blank"):
        chain.invoke(bad_question)


@pytest.mark.parametrize("bad_input", [123, {"question": 456}, {"other": "x"}])
def test_invalid_input_type_raises_type_error(bad_input: Any) -> None:
    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=[]),
        llm=FakeStructuredChatModel(),
    )
    with pytest.raises(TypeError):
        chain.invoke(bad_input)


def test_metadata_unknown_fake_base_chat_model_without_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

    fake_llm = UnknownFakeChatModel(
        structured_response=StructuredRAGAnswer(
            answer="Grounded fact.",
            citations=[Citation(chunk_id="id_1")],
            is_answerable=True,
        )
    )
    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=fake_llm,
    )
    result = chain.invoke("Test unknown LLM metadata")

    assert result.provider == "unknown"
    assert result.model == "unknown"


def test_metadata_gemini_like_model_without_settings() -> None:
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="Grounded fact.",
            citations=[Citation(chunk_id="id_1")],
            is_answerable=True,
        ),
        model="gemini-2.5-flash",
    )
    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=fake_llm,
    )
    result = chain.invoke("Test gemini-like metadata")

    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"


def test_metadata_mismatch_between_settings_and_injected_llm_prefers_llm() -> None:
    class FakeOpenAIChatModel:
        _llm_type = "openai-chat"
        model_name = "gpt-4o"

        def with_structured_output(self, schema: Any) -> RunnableLambda:
            return RunnableLambda(
                lambda _pv: StructuredRAGAnswer(
                    answer="Grounded fact.",
                    citations=[Citation(chunk_id="id_1")],
                    is_answerable=True,
                )
            )

    mismatched_settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
    )
    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=FakeOpenAIChatModel(),
        settings=mismatched_settings,
    )
    result = chain.invoke("Test provider mismatch")

    assert result.provider == "openai"
    assert result.model == "gpt-4o"


def test_metadata_missing_model_metadata_uses_unknown_or_consistent_settings() -> None:
    class GeminiWithoutModelAttr:
        _llm_type = "chat-google-generative-ai"

        def with_structured_output(self, schema: Any) -> RunnableLambda:
            return RunnableLambda(
                lambda _pv: StructuredRAGAnswer(
                    answer="Grounded fact.",
                    citations=[Citation(chunk_id="id_1")],
                    is_answerable=True,
                )
            )

    chain_no_settings = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=GeminiWithoutModelAttr(),
    )
    assert chain_no_settings.invoke("No settings").provider == "gemini"
    assert chain_no_settings.invoke("No settings").model == "unknown"

    consistent_settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
    )
    chain_consistent = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=GeminiWithoutModelAttr(),
        settings=consistent_settings,
    )
    res_consistent = chain_consistent.invoke("Consistent settings")
    assert res_consistent.provider == "gemini"
    assert res_consistent.model == "gemini-2.5-flash"

    contradictory_settings = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="gpt-4o",
    )
    chain_contradictory = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=GeminiWithoutModelAttr(),
        settings=contradictory_settings,
    )
    res_contradictory = chain_contradictory.invoke("Contradictory settings")
    assert res_contradictory.provider == "gemini"
    assert res_contradictory.model == "unknown"


def test_build_generation_chain_runs_without_retriever() -> None:
    docs = _sample_docs()
    fake_llm = FakeStructuredChatModel(
        response=StructuredRAGAnswer(
            answer="A DC Combiner combines two or more dc inputs.",
            citations=[Citation(chunk_id="id_1", source="spoof.pdf", page=999)],
            is_answerable=True,
        ),
        model="gemini-2.5-flash",
    )
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-2.5-flash")

    gen_chain = build_generation_chain(llm=fake_llm, settings=settings)
    result = gen_chain.invoke({"question": "What is a DC Combiner?", "documents": docs})

    assert isinstance(result, RAGChainOutput)
    assert len(fake_llm.invocations) == 1
    assert result.structured_answer.citations == [
        Citation(
            chunk_id="id_1",
            source="Article-690-Photovoltaic-PV-System.pdf",
            page=4,
        )
    ]
    assert [c["chunk_id"] for c in result.retrieved_chunks] == ["id_1", "id_2"]

    empty_res = gen_chain.invoke({"question": "No docs?", "documents": []})
    assert len(fake_llm.invocations) == 1
    assert empty_res.structured_answer.is_answerable is False
    assert empty_res.structured_answer.answer == ABSTENTION_ANSWER


def test_provider_http_400_invalid_argument_logs_safe_diagnostics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakeGoogleClientError(Exception):
        def __init__(self) -> None:
            self.code = 400
            self.status = "INVALID_ARGUMENT"
            self.message = (
                "Invalid JSON payload received in generationConfig.responseJsonSchema."
            )
            super().__init__("400 INVALID_ARGUMENT raw payload with x-goog-api-key=secret")

    class FakeGoogleInvalidRequestError(Exception):
        pass

    outer = FakeGoogleInvalidRequestError("Error calling model")
    outer.__cause__ = FakeGoogleClientError()

    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=FakeStructuredChatModel(error=outer),
    )

    with caplog.at_level(logging.ERROR, logger="src.llm.chain"), pytest.raises(
        RAGChainError
    ) as exc_info:
        chain.invoke("What is rapid shutdown?")

    assert exc_info.value.__cause__ is None
    assert str(exc_info.value) == (
        "RAG generation failed for provider 'gemini' (FakeGoogleInvalidRequestError)."
    )
    assert "FakeGoogleInvalidRequestError" in caplog.text
    assert "cause=FakeGoogleClientError" in caplog.text
    assert "code=400" in caplog.text
    assert "status=INVALID_ARGUMENT" in caplog.text
    assert "Invalid JSON payload received" in caplog.text
    assert "x-goog-api-key" not in caplog.text


def test_provider_error_missing_status_and_code_logs_exception_class(
    caplog: pytest.LogCaptureFixture,
) -> None:
    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=FakeStructuredChatModel(error=TimeoutError("raw socket timeout detail")),
    )

    with caplog.at_level(logging.ERROR, logger="src.llm.chain"), pytest.raises(
        RAGChainError
    ) as exc_info:
        chain.invoke("What is rapid shutdown?")

    assert "TimeoutError" in str(exc_info.value)
    assert "exception=TimeoutError" in caplog.text
    assert "code=" not in caplog.text
    assert "status=" not in caplog.text
    assert "raw socket timeout detail" not in caplog.text


@pytest.mark.parametrize(
    "unsafe_message",
    [
        "API key not valid: AIzaSyFakeSecretKey1234567890",
        "Request failed with Authorization: Bearer top-secret-jwt",
        "Header x-goog-api-key: secret-value rejected",
        "Failed near === RETRIEVED CONTEXT === sensitive document chunk",
    ],
)
def test_provider_diagnostics_suppresses_sensitive_messages_in_logs(
    caplog: pytest.LogCaptureFixture,
    unsafe_message: str,
) -> None:
    class FakeNestedError(Exception):
        def __init__(self, message: str) -> None:
            self.code = 400
            self.status = "INVALID_ARGUMENT"
            self.message = message
            super().__init__(message)

    outer = RuntimeError("Outer wrapper")
    outer.__cause__ = FakeNestedError(unsafe_message)

    chain = build_rag_chain(
        retriever=FakeCountingRetriever(docs=_sample_docs()),
        llm=FakeStructuredChatModel(error=outer),
    )

    with caplog.at_level(logging.ERROR, logger="src.llm.chain"), pytest.raises(
        RAGChainError
    ) as exc_info:
        chain.invoke("What is rapid shutdown?")

    assert "AIzaSyFakeSecretKey1234567890" not in caplog.text
    assert "top-secret-jwt" not in caplog.text
    assert "secret-value" not in caplog.text
    assert "sensitive document chunk" not in caplog.text
    assert "code=400" in caplog.text
    assert "status=INVALID_ARGUMENT" in caplog.text
    assert "message=" not in caplog.text
    assert str(exc_info.value) == (
        "RAG generation failed for provider 'gemini' (RuntimeError)."
    )
