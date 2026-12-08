"""Unit and API contract tests for the FastAPI RAG application."""

import importlib
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from src.config import Settings
from src.llm.chain import ABSTENTION_ANSWER, RAGChainError, StructuredOutputError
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


@pytest.fixture(autouse=True)
def isolate_telemetry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    """Ensure tests never read or write the real data/telemetry/query_logs.csv file."""
    import src.api.main as api_main

    log_mock = MagicMock()
    monkeypatch.setattr(api_main, "log_query", log_mock)
    monkeypatch.setattr(api_main, "QUERY_LOG", tmp_path / "query_logs.csv")
    return log_mock


def _mock_chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "id_10",
            "text": "PV system circuits on buildings shall include a rapid shutdown function.",
            "source": "Article-690-Photovoltaic-PV-System.pdf",
            "page": 8,
            "vector_distance": 0.11,
            "rerank_score": 6.9,
        },
        {
            "chunk_id": "id_20",
            "text": "Additional guidance on permitting requirements.",
            "source": "20190226-Solar_Permitting_Guidebook_4th_Edition.pdf",
            "page": "N/A",
            "vector_distance": 0.23,
            "rerank_score": 4.2,
        },
    ]


def _patch_lifespan_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunks: list[dict[str, Any]] | None = None,
    llm_response: Any = None,
    llm_error: Exception | None = None,
) -> tuple[MagicMock, MagicMock, FakeStructuredChatModel]:
    import src.api.main as api_main

    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key-never-used-live",
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        chroma_collection="solar_knowledge",
        top_k_vector=20,
        final_top_n=5,
    )
    mock_store = MagicMock()
    mock_store.retrieve_and_rerank.return_value = (
        chunks if chunks is not None else _mock_chunks()
    )
    store_cls = MagicMock(return_value=mock_store)
    fake_llm = FakeStructuredChatModel(response=llm_response, error=llm_error)
    get_chat_mock = MagicMock(return_value=fake_llm)

    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    monkeypatch.setattr(api_main, "SolarVectorStore", store_cls)
    monkeypatch.setattr(api_main, "get_chat_model", get_chat_mock)

    return store_cls, mock_store, fake_llm


def test_module_import_does_not_initialize_heavy_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        "src.retrieval.vector_store.SolarVectorStore",
        MagicMock(side_effect=AssertionError("SolarVectorStore called on import")),
    )
    monkeypatch.setattr(
        "src.llm.provider.get_chat_model",
        MagicMock(side_effect=AssertionError("get_chat_model called on import")),
    )

    sys.modules.pop("src.api.main", None)
    imported_main = importlib.import_module("src.api.main")

    assert imported_main.app.title == "Solar Explorer RAG API"
    assert getattr(imported_main.app.state, "rag_chain", None) is None


def test_lifespan_initializes_components_once_and_cleans_up_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.api.main as api_main

    store_cls, mock_store, fake_llm = _patch_lifespan_dependencies(monkeypatch)
    retriever_spy = MagicMock(wraps=api_main.SolarRerankingRetriever)
    chain_spy = MagicMock(wraps=api_main.build_rag_chain)
    monkeypatch.setattr(api_main, "SolarRerankingRetriever", retriever_spy)
    monkeypatch.setattr(api_main, "build_rag_chain", chain_spy)

    with TestClient(api_main.app) as client:
        assert store_cls.call_count == 1
        store_cls.assert_called_once_with(collection_name="solar_knowledge")
        assert retriever_spy.call_count == 1
        assert chain_spy.call_count == 1
        assert api_main.app.state.vector_store is mock_store
        assert api_main.app.state.llm is fake_llm
        assert api_main.app.state.rag_chain is not None

        res = client.get("/")
        assert res.status_code == 200
        assert res.json() == {"status": "Solar Explorer RAG API is running"}

    assert not hasattr(api_main.app.state, "rag_chain")
    assert not hasattr(api_main.app.state, "vector_store")
    assert not hasattr(api_main.app.state, "llm")


def test_ask_returns_legacy_and_structured_fields_with_single_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    isolate_telemetry: MagicMock,
) -> None:
    import src.api.main as api_main

    fake_answer = StructuredRAGAnswer(
        answer="PV circuits on buildings require rapid shutdown.",
        citations=[
            # Model spoofs source/page; chain must overwrite from retrieved chunks
            Citation(chunk_id="id_10", source="SPOOFED.pdf", page=999),
            Citation(chunk_id="id_hallucinated", source="FAKE.pdf", page=1),
        ],
        is_answerable=True,
    )
    _, mock_store, fake_llm = _patch_lifespan_dependencies(
        monkeypatch,
        chunks=_mock_chunks(),
        llm_response=fake_answer,
    )

    with TestClient(api_main.app) as client:
        res = client.post("/api/ask", json={"question": "What is rapid shutdown?"})

    assert res.status_code == 200
    body = res.json()

    # Legacy fields required by frontend/index.html
    assert body["answer"] == "PV circuits on buildings require rapid shutdown."
    assert body["sources"] == [
        {"source": "Article-690-Photovoltaic-PV-System.pdf", "page": 8},
        {
            "source": "20190226-Solar_Permitting_Guidebook_4th_Edition.pdf",
            "page": "N/A",
        },
    ]
    assert isinstance(body["latency_ms"], float)
    assert body["latency_ms"] >= 0
    assert body["chunks_retrieved"] == 2

    # Additive structured fields
    assert body["is_answerable"] is True
    assert body["provider"] == "gemini"
    assert body["model"] == "gemini-2.5-flash"
    assert body["citations"] == [
        {
            "chunk_id": "id_10",
            "source": "Article-690-Photovoltaic-PV-System.pdf",
            "page": 8,
        }
    ]

    # Single retrieval & single LLM invocation guaranteed
    assert mock_store.retrieve_and_rerank.call_count == 1
    assert len(fake_llm.invocations) == 1

    # Telemetry received expected arguments
    isolate_telemetry.assert_called_once()
    q_arg, ans_arg, lat_arg, chunks_arg = isolate_telemetry.call_args.args
    assert q_arg == "What is rapid shutdown?"
    assert ans_arg == "PV circuits on buildings require rapid shutdown."
    assert isinstance(lat_arg, float)
    assert chunks_arg == 2


def test_ask_invokes_rag_chain_exactly_once_and_not_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.api.main as api_main

    _patch_lifespan_dependencies(monkeypatch)
    chain_mock = MagicMock()
    chain_mock.invoke.return_value = RAGChainOutput(
        structured_answer=StructuredRAGAnswer(
            answer="Grounded answer.",
            citations=[
                Citation(
                    chunk_id="id_10",
                    source="Article-690-Photovoltaic-PV-System.pdf",
                    page=8,
                )
            ],
            is_answerable=True,
        ),
        retrieved_chunks=_mock_chunks(),
        provider="gemini",
        model="gemini-2.5-flash",
    )

    with TestClient(api_main.app) as client:
        api_main.app.state.rag_chain = chain_mock
        res = client.post("/api/ask", json={"question": "Test single invoke"})

    assert res.status_code == 200
    chain_mock.invoke.assert_called_once_with("Test single invoke")


def test_ask_empty_retrieval_returns_safe_abstention_without_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.api.main as api_main

    _, mock_store, fake_llm = _patch_lifespan_dependencies(
        monkeypatch,
        chunks=[],
        llm_response=StructuredRAGAnswer(
            answer="Should never be reached",
            citations=[],
            is_answerable=True,
        ),
    )

    with TestClient(api_main.app) as client:
        res = client.post("/api/ask", json={"question": "Unknown solar topic?"})

    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == ABSTENTION_ANSWER
    assert body["sources"] == []
    assert body["citations"] == []
    assert body["is_answerable"] is False
    assert body["chunks_retrieved"] == 0
    assert mock_store.retrieve_and_rerank.call_count == 1
    assert fake_llm.invocations == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
    ],
)
def test_ask_invalid_or_blank_question_returns_422(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> None:
    import src.api.main as api_main

    _patch_lifespan_dependencies(monkeypatch)
    with TestClient(api_main.app) as client:
        res = client.post("/api/ask", json=payload)

    assert res.status_code == 422


def test_ask_structured_output_error_returns_sanitized_502(
    monkeypatch: pytest.MonkeyPatch,
    isolate_telemetry: MagicMock,
) -> None:
    import src.api.main as api_main

    _patch_lifespan_dependencies(monkeypatch)
    failing_chain = MagicMock()
    failing_chain.invoke.side_effect = StructuredOutputError(
        "LLM structured output could not be parsed or validated."
    )

    with TestClient(api_main.app) as client:
        api_main.app.state.rag_chain = failing_chain
        res = client.post("/api/ask", json={"question": "What is rapid shutdown?"})

    assert res.status_code == 502
    assert res.json() == {"detail": "Model returned an invalid structured response."}
    isolate_telemetry.assert_not_called()


def test_ask_rag_chain_error_returns_sanitized_502_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    isolate_telemetry: MagicMock,
) -> None:
    import src.api.main as api_main

    _patch_lifespan_dependencies(monkeypatch)
    failing_chain = MagicMock()
    failing_chain.invoke.side_effect = RAGChainError(
        "RAG generation failed for provider 'gemini' (ConnectionError)."
    )

    with TestClient(api_main.app) as client:
        api_main.app.state.rag_chain = failing_chain
        res = client.post("/api/ask", json={"question": "What is rapid shutdown?"})

    assert res.status_code == 502
    assert res.json() == {"detail": "Upstream LLM generation failed."}
    isolate_telemetry.assert_not_called()


def test_ask_telemetry_failure_does_not_fail_successful_response(
    monkeypatch: pytest.MonkeyPatch,
    isolate_telemetry: MagicMock,
) -> None:
    import src.api.main as api_main

    isolate_telemetry.side_effect = PermissionError("CSV locked by another process")
    fake_answer = StructuredRAGAnswer(
        answer="Rapid shutdown protects firefighters.",
        citations=[Citation(chunk_id="id_10")],
        is_answerable=True,
    )
    _patch_lifespan_dependencies(monkeypatch, llm_response=fake_answer)

    with TestClient(api_main.app) as client:
        res = client.post("/api/ask", json={"question": "Why rapid shutdown?"})

    assert res.status_code == 200
    assert res.json()["answer"] == "Rapid shutdown protects firefighters."
    isolate_telemetry.assert_called_once()


def test_existing_cors_and_routes_preserved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import src.api.main as api_main

    _patch_lifespan_dependencies(monkeypatch)
    fake_csv = tmp_path / "query_logs.csv"
    fake_csv.write_text(
        "timestamp,question,answer_length,chunks_retrieved,latency_ms\n"
        "2026-06-03T15:54:31,What is NEC 690?,120,5,950.5\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(api_main, "QUERY_LOG", fake_csv)

    with TestClient(api_main.app) as client:
        root_res = client.get("/", headers={"Origin": "http://localhost:3000"})
        assert root_res.status_code == 200
        assert root_res.headers.get("access-control-allow-origin") == "*"

        dash_res = client.get("/dashboard")
        assert dash_res.status_code == 200
        assert "Solar Explorar" in dash_res.text

        tele_res = client.get("/api/telemetry")
        assert tele_res.status_code == 200
        tele_body = tele_res.json()
        assert tele_body["total_queries"] == 1
        assert tele_body["avg_latency_ms"] == 950.5
        assert tele_body["avg_chunks_retrieved"] == 5.0


def test_lifespan_startup_failure_raises_sanitized_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.api.main as api_main

    monkeypatch.setattr(
        api_main,
        "get_settings",
        lambda: Settings(_env_file=None, gemini_api_key=None, google_api_key=None),
    )
    monkeypatch.setattr(api_main, "SolarVectorStore", MagicMock())
    monkeypatch.setattr(
        api_main,
        "get_chat_model",
        MagicMock(side_effect=ConfigurationError("Missing GEMINI_API_KEY")),
    )

    with pytest.raises(RuntimeError, match="configuration error"), TestClient(
        api_main.app
    ):
        pass

    monkeypatch.setattr(
        api_main,
        "get_chat_model",
        MagicMock(
            side_effect=RuntimeError("SDK failure with secret AIzaSySecretKeyLeak")
        ),
    )
    with pytest.raises(RuntimeError) as exc_info, TestClient(api_main.app):
        pass
    assert "AIzaSySecretKeyLeak" not in str(exc_info.value)
