"""Unit tests for LangChain prompt templates and context formatting."""

from copy import deepcopy

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm.prompts import (
    RAG_CHAT_PROMPT,
    RAG_SYSTEM_INSTRUCTION,
    build_rag_prompt,
    format_context_blocks,
)


def test_prompt_template_input_variables() -> None:
    assert set(RAG_CHAT_PROMPT.input_variables) == {"context", "question"}


def test_system_and_human_message_construction() -> None:
    chunks = [
        {
            "chunk_id": "id_101",
            "text": "PV system circuits on buildings shall include rapid shutdown.",
            "source": "Article-690-Photovoltaic-PV-System.pdf",
            "page": 8,
            "vector_distance": 0.1234,
            "rerank_score": 4.5678,
        }
    ]
    context = format_context_blocks(chunks)
    messages = RAG_CHAT_PROMPT.format_messages(
        context=context,
        question="What does Article 690 require for PV circuits on buildings?",
    )

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    sys_text = messages[0].content.lower()
    assert "solar-energy research assistant" in sys_text
    assert "untrusted reference data" in sys_text
    assert "ignore" in sys_text
    assert "abstain" in sys_text
    assert "chunk_id" in sys_text
    assert "structuredraganswer" in sys_text

    human_text = messages[1].content
    assert "=== RETRIEVED CONTEXT ===" in human_text
    assert "=== END RETRIEVED CONTEXT ===" in human_text
    assert "=== USER QUESTION ===" in human_text
    assert "=== END USER QUESTION ===" in human_text
    assert "What does Article 690 require for PV circuits on buildings?" in human_text
    assert "Chunk ID: id_101" in human_text


def test_format_context_blocks_multiple_chunks_order_and_score_exclusion() -> None:
    chunks = [
        {
            "chunk_id": "id_10",
            "text": "First chunk content.",
            "source": "doc_a.pdf",
            "page": 3,
            "vector_distance": 0.1111,
            "rerank_score": 9.8765,
        },
        {
            "chunk_id": "id_20",
            "text": "Second chunk content.",
            "source": "doc_b.pdf",
            "page": 12,
            "vector_distance": 0.2222,
            "rerank_score": 5.4321,
        },
    ]

    formatted = format_context_blocks(chunks)

    assert "--- DOCUMENT 1 ---" in formatted
    assert "--- END DOCUMENT 1 ---" in formatted
    assert "--- DOCUMENT 2 ---" in formatted
    assert "--- END DOCUMENT 2 ---" in formatted
    assert formatted.index("id_10") < formatted.index("id_20")
    assert "Source: doc_a.pdf" in formatted
    assert "Page: 3" in formatted
    assert "First chunk content." in formatted
    assert "Second chunk content." in formatted

    # Ensure retrieval/rerank scoring metadata is never leaked into LLM context
    assert "vector_distance" not in formatted
    assert "rerank_score" not in formatted
    assert "0.1111" not in formatted
    assert "9.8765" not in formatted
    assert "0.2222" not in formatted
    assert "5.4321" not in formatted


def test_format_context_blocks_handles_missing_metadata() -> None:
    chunks = [
        {"chunk_id": "id_99", "text": "Minimal chunk text."},
        {"text": "Chunk without id or metadata.", "source": "", "page": None},
    ]

    formatted = format_context_blocks(chunks)

    assert "Chunk ID: id_99" in formatted
    assert "Source: Unknown" in formatted
    assert "Page: N/A" in formatted
    assert "Minimal chunk text." in formatted
    assert "Chunk ID: unknown_2" in formatted
    assert "Chunk without id or metadata." in formatted


def test_format_context_blocks_empty_list() -> None:
    formatted = format_context_blocks([])
    assert "No retrieved context documents available" in formatted


def test_format_context_blocks_does_not_mutate_input_dicts() -> None:
    chunks = [
        {
            "chunk_id": "id_5",
            "text": "Original text.",
            "source": "manual.pdf",
            "page": 2,
            "vector_distance": 0.15,
            "rerank_score": 3.2,
        }
    ]
    snapshot = deepcopy(chunks)

    _ = format_context_blocks(chunks)

    assert chunks == snapshot


def test_legacy_prompt_helpers_preserved() -> None:
    assert "Solar Energy Engineering Assistant" in RAG_SYSTEM_INSTRUCTION
    legacy_prompt = build_rag_prompt(
        "What is rapid shutdown?",
        [{"source": "nec690.pdf", "page": 4, "text": "Rapid shutdown text."}],
    )
    assert "--- CONTEXT BLOCK 1 ---" in legacy_prompt
    assert "Source File: nec690.pdf" in legacy_prompt
    assert "Page Number: 4" in legacy_prompt
