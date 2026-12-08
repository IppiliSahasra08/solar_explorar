"""Offline unit tests for safe and configurable evaluate.py (Milestones 6A and 6A.1)."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import evaluate


def test_parse_args_defaults() -> None:
    args = evaluate.parse_args([])

    assert args.output == "data/evaluation/ragas_results_langchain.json"
    assert args.partial_output == "data/evaluation/ragas_partial_langchain.json"
    assert args.telemetry is False
    assert args.limit is None
    assert args.overwrite is False


def test_parse_args_custom_flags_and_invalid_limit() -> None:
    args = evaluate.parse_args(
        [
            "--output",
            "custom/out.json",
            "--partial-output",
            "custom/partial.json",
            "--telemetry",
            "--limit",
            "5",
            "--overwrite",
        ]
    )

    assert args.output == "custom/out.json"
    assert args.partial_output == "custom/partial.json"
    assert args.telemetry is True
    assert args.limit == 5
    assert args.overwrite is True

    with pytest.raises(SystemExit):
        evaluate.parse_args(["--limit", "0"])

    with pytest.raises(SystemExit):
        evaluate.parse_args(["--limit", "-3"])


def test_relative_paths_resolve_against_project_root_regardless_of_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    resolved_out, resolved_partial = evaluate.validate_output_paths(
        "data/evaluation/new_results.json",
        "data/evaluation/new_partial.json",
        project_root=tmp_path,
    )

    assert resolved_out == (tmp_path / "data/evaluation/new_results.json").resolve()
    assert (
        resolved_partial == (tmp_path / "data/evaluation/new_partial.json").resolve()
    )


def test_duplicate_output_paths_rejected_without_creating_directories(
    tmp_path: Path,
) -> None:
    nested_dir = tmp_path / "nested_uncreated"

    with pytest.raises(ValueError, match="distinct"):
        evaluate.validate_output_paths(
            "nested_uncreated/same.json",
            "./nested_uncreated/same.json",
            project_root=tmp_path,
        )

    assert not nested_dir.exists()


@pytest.mark.parametrize(
    "protected_rel",
    [
        "data/evaluation/baseline_ragas_results.json",
        "data/evaluation/ragas_results.json",
        "data/evaluation/ragas_partial.json",
        "data/evaluation/questions.json",
    ],
)
def test_protected_baseline_paths_rejected_even_with_overwrite(
    tmp_path: Path,
    protected_rel: str,
) -> None:
    with pytest.raises(ValueError, match="protected"):
        evaluate.validate_output_paths(
            protected_rel,
            "data/evaluation/safe_partial.json",
            overwrite=True,
            project_root=tmp_path,
        )

    with pytest.raises(ValueError, match="protected"):
        evaluate.validate_output_paths(
            "data/evaluation/safe_output.json",
            protected_rel,
            overwrite=True,
            project_root=tmp_path,
        )


def test_existing_output_rejected_without_overwrite_and_allowed_with_overwrite(
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "data/evaluation/existing_out.json"
    partial_file = tmp_path / "data/evaluation/existing_partial.json"
    uncreated_parent = tmp_path / "should_not_exist"
    out_file.parent.mkdir(parents=True)
    out_file.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--overwrite"):
        evaluate.validate_output_paths(
            out_file,
            uncreated_parent / "partial.json",
            overwrite=False,
            project_root=tmp_path,
        )

    assert not uncreated_parent.exists()

    resolved_out, resolved_partial = evaluate.validate_output_paths(
        out_file,
        partial_file,
        overwrite=True,
        project_root=tmp_path,
    )
    assert resolved_out == out_file.resolve()
    assert resolved_partial == partial_file.resolve()


def test_select_questions_preserves_all_unless_limit_provided() -> None:
    sample = [{"id": f"Q{i:03d}", "question": f"Q{i}?"} for i in range(1, 146)]

    full = evaluate.select_questions(sample, limit=None)
    assert len(full) == 145

    limited = evaluate.select_questions(sample, limit=5)
    assert len(limited) == 5
    assert [q["id"] for q in limited] == ["Q001", "Q002", "Q003", "Q004", "Q005"]

    with pytest.raises(ValueError, match="positive"):
        evaluate.select_questions(sample, limit=0)


def test_telemetry_controls_log_query_and_handles_oserror_non_fatally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_mock = MagicMock()
    monkeypatch.setattr(evaluate, "log_query", log_mock)

    fake_store = MagicMock()
    fake_store.retrieve_and_rerank.return_value = [
        {"chunk_id": "id_1", "text": "Solar context.", "source": "doc.pdf", "page": 1}
    ]
    fake_gen = MagicMock()
    fake_gen.generate_answer.return_value = "Grounded answer [Source: doc.pdf, Page: 1]."

    questions = [{"id": "Q001", "question": "What is PV?", "ground_truth": "PV."}]

    evaluate.run_rag_system(
        questions,
        enable_telemetry=False,
        vector_store=fake_store,
        generator=fake_gen,
    )
    log_mock.assert_not_called()

    evaluate.run_rag_system(
        questions,
        enable_telemetry=True,
        vector_store=fake_store,
        generator=fake_gen,
    )
    log_mock.assert_called_once()

    # Failed answers must never log telemetry
    log_mock.reset_mock()
    fake_gen.generate_answer.return_value = "❌ LLM Execution Failure: Bad key"
    failed_run = evaluate.run_rag_system(
        questions,
        enable_telemetry=True,
        vector_store=fake_store,
        generator=fake_gen,
    )
    log_mock.assert_not_called()
    assert len(failed_run["failures"]) == 1

    # OSError in log_query must not discard a valid answer
    fake_gen.generate_answer.return_value = "Grounded answer [Source: doc.pdf, Page: 1]."
    monkeypatch.setattr(evaluate, "log_query", MagicMock(side_effect=PermissionError("locked")))
    resilient_run = evaluate.run_rag_system(
        questions,
        enable_telemetry=True,
        vector_store=fake_store,
        generator=fake_gen,
    )
    assert resilient_run["response"] == ["Grounded answer [Source: doc.pdf, Page: 1]."]
    assert resilient_run["failures"] == []


@pytest.mark.parametrize(
    ("raw_answer", "expected_category"),
    [
        ("❌ LLM Execution Failure: RAG generation failed.", "llm_execution_failure"),
        ("❌ Structured Output Failure: Invalid schema.", "structured_output_failure"),
        ("❌ Gemini API Execution Failure: Bad request.", "llm_execution_failure"),
        ("❌ Unknown failure", "generator_error"),
        ("⚠️ Gemini returned an empty response. Check safety settings.", "empty_llm_response"),
        ("Error: Connection dropped", "pipeline_exception"),
        ("   ", "empty_answer"),
        (None, "invalid_response_type"),
    ],
)
def test_classify_generation_failure_detects_known_error_prefixes(
    raw_answer: Any,
    expected_category: str,
) -> None:
    result = evaluate.classify_generation_failure(raw_answer)
    assert result is not None
    assert result[0] == expected_category


def test_run_rag_system_records_failures_separately_and_redacts_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluate, "log_query", MagicMock())

    fake_store = MagicMock()
    fake_store.retrieve_and_rerank.return_value = [
        {
            "chunk_id": "id_1",
            "text": "SENSITIVE_DOCUMENT_BODY_TEXT",
            "source": "doc.pdf",
            "page": 1,
        }
    ]
    fake_gen = MagicMock()
    fake_gen.generate_answer.side_effect = [
        "Valid grounded solar answer.",
        "❌ LLM Execution Failure: Bad key AIzaSySecretDoNotLeak12345",
        RuntimeError(
            "SENSITIVE_DOCUMENT_BODY_TEXT === RETRIEVED CONTEXT === "
            "AIzaSySecretKey12345 token=supersecret-token"
        ),
    ]

    questions = [
        {"id": "Q001", "question": "Valid question?", "ground_truth": "Valid."},
        {"id": "Q002", "question": "Failing LLM question?", "ground_truth": "Ans2."},
        {"id": "Q003", "question": "Exception question?", "ground_truth": "Ans3."},
    ]

    eval_data = evaluate.run_rag_system(
        questions,
        enable_telemetry=False,
        vector_store=fake_store,
        generator=fake_gen,
    )

    assert eval_data["total_questions"] == 3
    assert eval_data["user_input"] == ["Valid question?"]
    assert eval_data["response"] == ["Valid grounded solar answer."]
    assert len(eval_data["failures"]) == 2

    fail_1, fail_2 = eval_data["failures"]
    assert fail_1["question_id"] == "Q002"
    assert fail_1["error_category"] == "llm_execution_failure"
    assert "AIzaSySecretDoNotLeak12345" not in fail_1["error_message"]
    assert "SENSITIVE_DOCUMENT_BODY_TEXT" not in fail_1["error_message"]

    assert fail_2["question_id"] == "Q003"
    assert fail_2["error_category"] == "pipeline_exception"
    assert fail_2["error_message"] == "Unhandled exception: RuntimeError"
    assert "supersecret-token" not in fail_2["error_message"]
    assert "AIzaSySecretKey12345" not in fail_2["error_message"]
    assert "SENSITIVE_DOCUMENT_BODY_TEXT" not in fail_2["error_message"]
    assert "=== RETRIEVED CONTEXT ===" not in fail_2["error_message"]

    report = evaluate.build_final_report(
        {
            "faithfulness": 0.9,
            "answer_relevance": 0.85,
            "context_recall": 0.8,
            "context_precision": 0.75,
        },
        eval_data,
    )
    assert report["status"] == "partial_with_failures"
    assert report["total_questions"] == 3
    assert report["evaluated_questions"] == 1
    assert report["failed_questions"] == 2


def test_main_rejects_protected_path_before_touching_models_or_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluate,
        "SolarVectorStore",
        MagicMock(side_effect=AssertionError("Must not load SolarVectorStore")),
    )
    monkeypatch.setattr(
        evaluate,
        "SolarRAGGenerator",
        MagicMock(side_effect=AssertionError("Must not load SolarRAGGenerator")),
    )

    exit_code = evaluate.main(
        ["--output", "data/evaluation/baseline_ragas_results.json", "--overwrite"]
    )
    assert exit_code == 1


@pytest.mark.parametrize(
    "protected_alias",
    [
        "data/evaluation/../evaluation/baseline_ragas_results.json",
        "DATA/EVALUATION/BASELINE_RAGAS_RESULTS.JSON",
        r"Data\Evaluation\Ragas_Results.json",
        "data/evaluation/../evaluation/ragas_partial.json",
        "DATA/EVALUATION/QUESTIONS.JSON",
    ],
)
def test_validate_output_paths_rejects_traversal_and_case_aliases(
    protected_alias: str,
    tmp_path: Path,
) -> None:
    safe_other = tmp_path / "safe.json"
    with pytest.raises(ValueError, match="Refusing to write"):
        evaluate.validate_output_paths(protected_alias, safe_other, overwrite=True)

    with pytest.raises(ValueError, match="Refusing to write"):
        evaluate.validate_output_paths(safe_other, protected_alias, overwrite=True)


def test_entry_points_reject_protected_paths_directly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Refusing to write"):
        evaluate.save_results({"scores": {}}, "DATA/EVALUATION/BASELINE_RAGAS_RESULTS.JSON")

    with pytest.raises(ValueError, match="Refusing to write"):
        evaluate.evaluate_with_ragas(
            {
                "user_input": ["Q"],
                "response": ["A"],
                "retrieved_contexts": [["C"]],
                "reference": ["G"],
            },
            evaluator_llm=MagicMock(),
            evaluator_embeddings=MagicMock(),
            partial_output_path="data/evaluation/../evaluation/ragas_partial.json",
        )

    assert not (tmp_path / "should_not_exist").exists()


def test_directory_output_targets_rejected_even_with_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "out_dir"
    partial_dir = tmp_path / "partial_dir"
    out_dir.mkdir()
    partial_dir.mkdir()

    safe_file = tmp_path / "safe.json"

    for overwrite_flag in (False, True):
        with pytest.raises(ValueError, match="existing directory"):
            evaluate.validate_output_paths(out_dir, safe_file, overwrite=overwrite_flag)

        with pytest.raises(ValueError, match="existing directory"):
            evaluate.validate_output_paths(safe_file, partial_dir, overwrite=overwrite_flag)

    monkeypatch.setattr(
        evaluate,
        "SolarVectorStore",
        MagicMock(side_effect=AssertionError("Must not load SolarVectorStore")),
    )
    monkeypatch.setattr(
        evaluate,
        "SolarRAGGenerator",
        MagicMock(side_effect=AssertionError("Must not load SolarRAGGenerator")),
    )
    assert (
        evaluate.main(
            [
                "--output",
                str(out_dir),
                "--partial-output",
                str(safe_file),
                "--overwrite",
            ]
        )
        == 1
    )


def test_zero_successful_generations_skips_ragas_and_returns_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_eval = {
        "user_input": [],
        "response": [],
        "retrieved_contexts": [],
        "reference": [],
    }
    zero_scores = evaluate.evaluate_with_ragas(
        empty_eval,
        evaluator_llm=MagicMock(),
        evaluator_embeddings=MagicMock(),
        partial_output_path=tmp_path / "unused_partial.json",
    )
    assert zero_scores == {
        "faithfulness": None,
        "answer_relevance": None,
        "context_recall": None,
        "context_precision": None,
    }

    dataset_path = tmp_path / "questions.json"
    dataset_path.write_text(
        json.dumps(
            [
                {"id": "Q1", "question": "Q1?", "ground_truth": "G1"},
                {"id": "Q2", "question": "Q2?", "ground_truth": "G2"},
            ]
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "out.json"
    partial_path = tmp_path / "partial.json"

    fake_store = MagicMock()
    fake_store.retrieve_and_rerank.return_value = [
        {"chunk_id": "c1", "text": "ctx", "source": "s.pdf", "page": 1}
    ]
    fake_gen = MagicMock()
    fake_gen.generate_answer.return_value = "❌ LLM Execution Failure: Bad key AIzaSySecretKey"

    ragas_llm_mock = MagicMock(side_effect=AssertionError("Must not init RAGAS LLM"))
    ragas_emb_mock = MagicMock(side_effect=AssertionError("Must not init RAGAS embeddings"))
    ragas_eval_mock = MagicMock(side_effect=AssertionError("Must not call ragas.evaluate"))

    monkeypatch.setattr(evaluate, "DEFAULT_QUESTIONS_REL", str(dataset_path))
    monkeypatch.setattr(evaluate, "SolarVectorStore", lambda **_kw: fake_store)
    monkeypatch.setattr(evaluate, "SolarRAGGenerator", lambda: fake_gen)
    monkeypatch.setattr(
        evaluate,
        "get_settings",
        lambda: SimpleNamespace(
            chroma_collection="solar_knowledge",
            top_k_vector=20,
            final_top_n=5,
            resolve_gemini_api_key=lambda: "fake-key",
        ),
    )
    monkeypatch.setattr(evaluate, "init_evaluator_llm", ragas_llm_mock)
    monkeypatch.setattr(evaluate, "init_evaluator_embeddings", ragas_emb_mock)
    monkeypatch.setattr(evaluate, "evaluate", ragas_eval_mock)

    exit_code = evaluate.main(
        ["--output", str(out_path), "--partial-output", str(partial_path)]
    )
    assert exit_code == 1
    assert out_path.exists()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["evaluated_questions"] == 0
    assert saved["failed_questions"] == 2
    assert len(saved["failures"]) == 2
    ragas_llm_mock.assert_not_called()
    ragas_emb_mock.assert_not_called()
    ragas_eval_mock.assert_not_called()


def test_partial_checkpointing_with_mocked_ragas_writes_tmp_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    partial_path = tmp_path / "ragas_partial_test.json"
    eval_data = {
        "user_input": ["Q1", "Q2", "Q3", "Q4"],
        "response": ["A1", "A2", "A3", "A4"],
        "retrieved_contexts": [["C1"], ["C2"], ["C3"], ["C4"]],
        "reference": ["G1", "G2", "G3", "G4"],
    }

    def fake_ragas_evaluate(
        dataset, metrics, raise_exceptions=False, run_config=None
    ):
        n = len(dataset)
        return {
            "faithfulness": [0.9] * n,
            "answer_relevancy": [0.85] * n,
            "context_precision": [0.8] * n,
            "context_recall": [0.75] * n,
        }

    monkeypatch.setattr(evaluate, "evaluate", fake_ragas_evaluate)
    monkeypatch.setattr(evaluate.time, "sleep", lambda *_args, **_kwargs: None)

    scores = evaluate.evaluate_with_ragas(
        eval_data,
        evaluator_llm=MagicMock(),
        evaluator_embeddings=MagicMock(),
        partial_output_path=partial_path,
    )

    assert partial_path.exists()
    partial_payload = json.loads(partial_path.read_text(encoding="utf-8"))
    assert partial_payload["batches_done"] == 1
    assert partial_payload["total_batches"] == 1
    assert partial_payload["faithfulness"] == pytest.approx(0.9)
    assert scores["faithfulness"] == pytest.approx(0.9)
    assert scores["answer_relevance"] == pytest.approx(0.85)
    assert scores["context_precision"] == pytest.approx(0.8)
    assert scores["context_recall"] == pytest.approx(0.75)


def test_main_offline_smoke_with_limit_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "questions.json"
    dataset_path.write_text(
        json.dumps(
            [
                {"id": "Q1", "question": "Q1?", "ground_truth": "G1"},
                {"id": "Q2", "question": "Q2?", "ground_truth": "G2"},
                {"id": "Q3", "question": "Q3?", "ground_truth": "G3"},
            ]
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "smoke_out.json"
    partial_path = tmp_path / "smoke_partial.json"

    fake_store = MagicMock()
    fake_store.retrieve_and_rerank.return_value = [
        {"chunk_id": "c1", "text": "Solar context.", "source": "doc.pdf", "page": 1}
    ]
    fake_gen = MagicMock()
    fake_gen.generate_answer.return_value = "Grounded answer [Source: doc.pdf, Page: 1]."

    log_mock = MagicMock()
    monkeypatch.setattr(evaluate, "DEFAULT_QUESTIONS_REL", str(dataset_path))
    monkeypatch.setattr(evaluate, "SolarVectorStore", lambda **_kw: fake_store)
    monkeypatch.setattr(evaluate, "SolarRAGGenerator", lambda: fake_gen)
    monkeypatch.setattr(evaluate, "log_query", log_mock)
    monkeypatch.setattr(
        evaluate,
        "get_settings",
        lambda: SimpleNamespace(
            chroma_collection="solar_knowledge",
            top_k_vector=20,
            final_top_n=5,
            resolve_gemini_api_key=lambda: "fake-key",
        ),
    )
    monkeypatch.setattr(evaluate, "init_evaluator_llm", lambda: MagicMock())
    monkeypatch.setattr(evaluate, "init_evaluator_embeddings", lambda: MagicMock())
    monkeypatch.setattr(
        evaluate,
        "evaluate",
        lambda dataset, **_kw: {
            "faithfulness": [0.9] * len(dataset),
            "answer_relevancy": [0.8] * len(dataset),
            "context_precision": [0.85] * len(dataset),
            "context_recall": [0.95] * len(dataset),
        },
    )

    exit_code = evaluate.main(
        [
            "--limit",
            "2",
            "--output",
            str(out_path),
            "--partial-output",
            str(partial_path),
        ]
    )

    assert exit_code == 0
    log_mock.assert_not_called()
    assert fake_gen.generate_answer.call_count == 2
    assert partial_path.exists()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["status"] == "success"
    assert saved["total_questions"] == 2
    assert saved["evaluated_questions"] == 2
    assert saved["failed_questions"] == 0
