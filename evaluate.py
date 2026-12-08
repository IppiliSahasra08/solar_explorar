"""RAG Evaluation Script using RAGAS with local LLM.

Evaluates the Solar Explorer RAG system against ground truth questions.
Uses Ollama with a local judge model (or similar) for zero evaluator API costs.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Ensure the project root is on sys.path for local package imports
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from datasets import Dataset
from langchain_community.embeddings import OllamaEmbeddings
from openai import OpenAI
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.metrics._answer_relevance import answer_relevancy
from ragas.metrics._context_precision import context_precision
from ragas.metrics._context_recall import context_recall
from ragas.metrics._faithfulness import faithfulness
from ragas.run_config import RunConfig

from src.config import get_settings
from src.llm.generator import SolarRAGGenerator
from src.retrieval.vector_store import SolarVectorStore
from src.telemetry.logger import log_query

DEFAULT_OUTPUT_REL = "data/evaluation/ragas_results_langchain.json"
DEFAULT_PARTIAL_OUTPUT_REL = "data/evaluation/ragas_partial_langchain.json"
DEFAULT_QUESTIONS_REL = "data/evaluation/questions.json"

PROTECTED_EVAL_REL_PATHS = (
    Path("data/evaluation/baseline_ragas_results.json"),
    Path("data/evaluation/ragas_results.json"),
    Path("data/evaluation/ragas_partial.json"),
    Path("data/evaluation/questions.json"),
)

_SENSITIVE_ERROR_PATTERN = re.compile(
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


def _positive_int(raw_value: str) -> int:
    """Argparse type validator requiring a strictly positive integer."""
    try:
        value = int(raw_value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid integer value: {raw_value!r}"
        ) from None
    if value <= 0:
        raise argparse.ArgumentTypeError("--limit must be a positive integer.")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for safe evaluation runs."""
    parser = argparse.ArgumentParser(
        description="Run Solar Explorer RAG evaluation using RAGAS and Ollama."
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_REL),
        help="Output JSON path for final evaluation results (relative to project root).",
    )
    parser.add_argument(
        "--partial-output",
        default=str(DEFAULT_PARTIAL_OUTPUT_REL),
        help="Output JSON path for batch progress checkpoints (relative to project root).",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Append evaluation queries to data/telemetry/query_logs.csv (disabled by default).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Optional positive integer limit on number of evaluation questions.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing non-protected output and partial-output files.",
    )
    return parser.parse_args(argv)


def resolve_project_path(
    raw_path: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolve a path relative to project_root regardless of current working directory."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    return (project_root / candidate).resolve()


def _normalized_path_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _assert_not_protected(
    target: Path,
    label: str = "target",
    project_root: Path = PROJECT_ROOT,
) -> None:
    """Refuse to write to any protected baseline or dataset path."""
    protected_keys = {
        _normalized_path_key(resolve_project_path(rel, project_root=project_root)): rel
        for rel in PROTECTED_EVAL_REL_PATHS
    }
    key = _normalized_path_key(target)
    if key in protected_keys:
        raise ValueError(
            f"Refusing to write {label} to protected file '{protected_keys[key]}'."
        )


def _assert_not_directory(target: Path, label: str = "target") -> None:
    """Refuse an existing directory path as a JSON file output target."""
    if target.exists() and target.is_dir():
        raise ValueError(
            f"{label} points to an existing directory, expected a file path: {target}"
        )


def validate_output_paths(
    output_path: str | Path,
    partial_output_path: str | Path,
    *,
    overwrite: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, Path]:
    """Resolve and validate evaluation output paths before touching the filesystem.

    Does not create parent directories so failed validations leave disk untouched.
    """
    resolved_output = resolve_project_path(output_path, project_root=project_root)
    resolved_partial = resolve_project_path(
        partial_output_path, project_root=project_root
    )

    if _normalized_path_key(resolved_output) == _normalized_path_key(resolved_partial):
        raise ValueError(
            "--output and --partial-output must refer to distinct file paths."
        )

    for label, target in (
        ("--output", resolved_output),
        ("--partial-output", resolved_partial),
    ):
        _assert_not_protected(target, label=label, project_root=project_root)
        _assert_not_directory(target, label=label)

    if not overwrite:
        for label, target in (
            ("--output", resolved_output),
            ("--partial-output", resolved_partial),
        ):
            if target.exists():
                raise FileExistsError(
                    f"{label} target already exists: {target}. Pass --overwrite to replace it."
                )

    return resolved_output, resolved_partial


def _sanitize_failure_message(raw_message: str) -> str:
    """Redact potential credentials and collapse whitespace to a single bounded line."""
    collapsed = " ".join(raw_message.split())
    sanitized = _SENSITIVE_ERROR_PATTERN.sub("[REDACTED]", collapsed)
    return sanitized[:240]


def classify_generation_failure(answer: Any) -> tuple[str, str] | None:
    """Detect known generator error strings and return (error_category, sanitized_message)."""
    if not isinstance(answer, str):
        return (
            "invalid_response_type",
            f"Generator returned unexpected type: {type(answer).__name__}",
        )

    stripped = answer.strip()
    if not stripped:
        return ("empty_answer", "Generator returned an empty string.")

    if stripped.startswith("❌"):
        if "Structured Output Failure" in stripped:
            category = "structured_output_failure"
        elif (
            "LLM Execution Failure" in stripped
            or "Gemini API Execution Failure" in stripped
        ):
            category = "llm_execution_failure"
        else:
            category = "generator_error"
        return (category, _sanitize_failure_message(stripped))

    if stripped.startswith("⚠️ Gemini returned an empty response"):
        return ("empty_llm_response", _sanitize_failure_message(stripped))

    if stripped.startswith("Error:"):
        return ("pipeline_exception", _sanitize_failure_message(stripped))

    return None


def load_questions(json_path: str) -> list:
    """Load evaluation questions from JSON file."""
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def select_questions(
    questions: list[dict[str, Any]],
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return full question list unless an explicit positive limit is provided."""
    if limit is None:
        return list(questions)
    if limit <= 0:
        raise ValueError("limit must be a positive integer.")
    return list(questions[:limit])


def init_evaluator_llm():
    ollama_client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    return llm_factory(model="gemma2-ctx8k", provider="openai", client=ollama_client)


def init_evaluator_embeddings():
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434",
    )
    return LangchainEmbeddingsWrapper(embeddings)


def run_rag_system(
    questions: list[dict[str, Any]],
    top_k_vector: int = 20,
    final_top_n: int = 5,
    *,
    enable_telemetry: bool = True,
    vector_store: SolarVectorStore | None = None,
    generator: SolarRAGGenerator | None = None,
) -> dict[str, Any]:
    """Run the RAG system on questions, separating valid answers from failures."""
    print("\n🚀 Running RAG system on all questions...")

    v_store = vector_store or SolarVectorStore(
        collection_name=get_settings().chroma_collection
    )
    rag_generator = generator or SolarRAGGenerator()

    results: dict[str, Any] = {
        "user_input": [],
        "response": [],
        "retrieved_contexts": [],
        "reference": [],
        "failures": [],
        "total_questions": len(questions),
    }

    print(f"📊 Processing {len(questions)} questions...\n")
    print("-" * 80)

    for idx, q in enumerate(questions, 1):
        question_text = q["question"]
        question_id = str(q.get("id") or f"idx_{idx}")
        ground_truth = q.get("ground_truth", "")

        print(f"\n[{idx}/{len(questions)}] {question_text[:65]}...")

        try:
            retrieved_chunks = v_store.retrieve_and_rerank(
                question=question_text,
                top_k_vector=top_k_vector,
                final_top_n=final_top_n,
            )

            start = time.time()
            answer = rag_generator.generate_answer(
                question=question_text,
                retrieved_chunks=retrieved_chunks,
            )
            latency_ms = (time.time() - start) * 1000

            failure = classify_generation_failure(answer)
            if failure is not None:
                category, sanitized_msg = failure
                results["failures"].append(
                    {
                        "question_id": question_id,
                        "error_category": category,
                        "error_message": sanitized_msg,
                    }
                )
                print(f"   ✗ Generation failure ({category}): {sanitized_msg}")
                continue

            if enable_telemetry:
                try:
                    log_query(question_text, answer, latency_ms, len(retrieved_chunks))
                except OSError as tele_exc:
                    print(
                        f"   ⚠ Telemetry logging skipped ({type(tele_exc).__name__})"
                    )

            contexts = [c["text"] for c in retrieved_chunks]
            results["user_input"].append(question_text)
            results["response"].append(answer)
            results["retrieved_contexts"].append(contexts)
            results["reference"].append(ground_truth)

            print(
                f"   ✓ Answer: {len(answer)} chars | Contexts: {len(contexts)} chunks"
            )

        except Exception as exc:  # noqa: BLE001 - isolate per-question failure without leaking raw exception text
            exc_name = type(exc).__name__
            safe_msg = f"Unhandled exception: {exc_name}"
            results["failures"].append(
                {
                    "question_id": question_id,
                    "error_category": "pipeline_exception",
                    "error_message": safe_msg,
                }
            )
            print(f"   ✗ Error ({exc_name})")

    print("\n" + "-" * 80)
    return results


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temp file in the target directory + os.replace()."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, indent=2, ensure_ascii=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def evaluate_with_ragas(
    eval_data: dict[str, Any],
    evaluator_llm,
    evaluator_embeddings,
    partial_output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute RAGAS metrics over valid generated responses and checkpoint batches."""
    print("\n🔬 Computing RAGAS metrics...")

    resolved_partial = resolve_project_path(
        partial_output_path
        if partial_output_path is not None
        else DEFAULT_PARTIAL_OUTPUT_REL
    )
    _assert_not_protected(resolved_partial, label="partial_output_path")
    _assert_not_directory(resolved_partial, label="partial_output_path")

    questions = eval_data["user_input"]
    if not questions:
        print("   ⚠ No valid answers available for RAGAS evaluation.")
        return {
            "faithfulness": None,
            "answer_relevance": None,
            "context_recall": None,
            "context_precision": None,
        }

    faithfulness.llm = evaluator_llm
    answer_relevancy.llm = evaluator_llm
    answer_relevancy.embeddings = evaluator_embeddings
    context_recall.llm = evaluator_llm
    context_precision.llm = evaluator_llm

    batch_size = 5
    all_scores: dict[str, list[float]] = {
        "faithfulness": [],
        "answer_relevancy": [],
        "context_recall": [],
        "context_precision": [],
    }

    total_batches = (len(questions) + batch_size - 1) // batch_size
    ragas_keys = ("user_input", "response", "retrieved_contexts", "reference")

    resolved_partial.parent.mkdir(parents=True, exist_ok=True)

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(questions))

        print(f"\n   Batch {batch_idx + 1}/{total_batches} (questions {start + 1}–{end})")

        batch_data = {k: eval_data[k][start:end] for k in ragas_keys}
        dataset = Dataset.from_dict(batch_data)

        run_config = RunConfig(
            timeout=180, max_retries=3, max_wait=60, max_workers=1
        )

        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_recall,
                context_precision,
            ],
            raise_exceptions=False,
            run_config=run_config,
        )

        for key, score_list in all_scores.items():
            val = result[key]
            if isinstance(val, list):
                valid = [v for v in val if v is not None and not np.isnan(v)]
                score_list.append(float(np.mean(valid)) if valid else 0.0)
            elif val is not None and not np.isnan(float(val)):
                score_list.append(float(val))
            else:
                score_list.append(0.0)

        intermediate = {
            "faithfulness": float(np.mean(all_scores["faithfulness"]))
            if all_scores["faithfulness"]
            else 0.0,
            "answer_relevance": float(np.mean(all_scores["answer_relevancy"]))
            if all_scores["answer_relevancy"]
            else 0.0,
            "context_recall": float(np.mean(all_scores["context_recall"]))
            if all_scores["context_recall"]
            else 0.0,
            "context_precision": float(np.mean(all_scores["context_precision"]))
            if all_scores["context_precision"]
            else 0.0,
            "batches_done": batch_idx + 1,
            "total_batches": total_batches,
        }
        _atomic_write_json(resolved_partial, intermediate)
        print(f"   💾 Progress saved ({batch_idx + 1}/{total_batches} batches)")

    scores = {
        "faithfulness": float(np.mean(all_scores["faithfulness"])),
        "answer_relevance": float(np.mean(all_scores["answer_relevancy"])),
        "context_recall": float(np.mean(all_scores["context_recall"])),
        "context_precision": float(np.mean(all_scores["context_precision"])),
    }

    print("   ✓ RAGAS evaluation complete")
    return scores


def save_results(scores: dict[str, Any], output_path: str | Path) -> None:
    """Save evaluation results JSON to output_path after checking protected paths."""
    target = resolve_project_path(output_path)
    _assert_not_protected(target, label="output_path")
    _assert_not_directory(target, label="output_path")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Results saved to: {target}")


def build_final_report(
    scores: dict[str, Any],
    eval_data: dict[str, Any],
) -> dict[str, Any]:
    """Construct final evaluation payload with explicit failure tracking."""
    failures: list[dict[str, Any]] = list(eval_data.get("failures") or [])
    total_questions = int(
        eval_data.get(
            "total_questions",
            len(eval_data.get("user_input", [])) + len(failures),
        )
    )
    evaluated_questions = len(eval_data.get("user_input", []))
    failed_questions = len(failures)

    if evaluated_questions == 0:
        status = "failed"
    elif failed_questions > 0:
        status = "partial_with_failures"
    else:
        status = "success"

    return {
        "status": status,
        "total_questions": total_questions,
        "evaluated_questions": evaluated_questions,
        "failed_questions": failed_questions,
        "faithfulness": scores.get("faithfulness"),
        "answer_relevance": scores.get("answer_relevance"),
        "context_recall": scores.get("context_recall"),
        "context_precision": scores.get("context_precision"),
        "failures": failures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Main evaluation workflow."""
    args = parse_args(argv)

    print("=" * 80)
    print("🚀 Solar Explorer RAG Evaluation (RAGAS + Ollama)")
    print("=" * 80)

    try:
        results_path, partial_results_path = validate_output_paths(
            args.output,
            args.partial_output,
            overwrite=args.overwrite,
        )
    except (ValueError, FileExistsError) as exc:
        print(f"❌ Output path validation error: {exc}")
        return 1

    settings = get_settings()
    if not settings.resolve_gemini_api_key():
        print("❌ Error: GEMINI_API_KEY (or GOOGLE_API_KEY fallback) is missing.")
        print("   The RAG generator needs an API key to generate answers.")
        return 1

    questions_path = resolve_project_path(DEFAULT_QUESTIONS_REL)
    if not questions_path.exists():
        print(f"\n❌ Error: Questions file not found at {questions_path}")
        print("   Please ensure data/evaluation/questions.json exists")
        return 1

    all_questions = load_questions(str(questions_path))
    questions = select_questions(all_questions, limit=args.limit)

    print("\n📋 Configuration:")
    print(f"   Questions: {len(questions)} / {len(all_questions)} total")
    print(f"   Retrieval: Vector Search ({settings.top_k_vector}) → Rerank ({settings.final_top_n})")
    print(f"   Output: {results_path}")
    print(f"   Partial Output: {partial_results_path}")
    print(
        f"   Telemetry Logging: {'enabled (--telemetry)' if args.telemetry else 'disabled (default)'}"
    )

    print("\n" + "=" * 80)
    print("PHASE 1: RAG Response Generation")
    print("=" * 80)
    eval_data = run_rag_system(
        questions,
        top_k_vector=settings.top_k_vector,
        final_top_n=settings.final_top_n,
        enable_telemetry=args.telemetry,
    )

    failures = eval_data.get("failures", [])
    if failures:
        print(f"\n⚠️ Generation failures recorded: {len(failures)} / {len(questions)}")

    if eval_data["user_input"]:
        print("\n" + "=" * 80)
        print("PHASE 2: RAGAS Evaluation")
        print("=" * 80)
        evaluator_llm = init_evaluator_llm()
        evaluator_embeddings = init_evaluator_embeddings()
        scores = evaluate_with_ragas(
            eval_data,
            evaluator_llm,
            evaluator_embeddings,
            partial_output_path=partial_results_path,
        )
    else:
        scores = {
            "faithfulness": None,
            "answer_relevance": None,
            "context_recall": None,
            "context_precision": None,
        }

    final_report = build_final_report(scores, eval_data)
    save_results(final_report, results_path)

    print("\n" + "=" * 80)
    print(f"📈 EVALUATION SUMMARY (status={final_report['status']})")
    print("=" * 80)
    print(f"  Evaluated: {final_report['evaluated_questions']} / {final_report['total_questions']}")
    print(f"  Failures:  {final_report['failed_questions']}")
    for metric_key, label in (
        ("faithfulness", "Faithfulness"),
        ("answer_relevance", "Answer Relevance"),
        ("context_recall", "Context Recall"),
        ("context_precision", "Context Precision"),
    ):
        val = final_report[metric_key]
        val_str = f"{val:.4f}" if isinstance(val, float) else "N/A"
        print(f"  {label:<18} {val_str}")
    print("=" * 80)

    if final_report["failed_questions"] > 0:
        print("\n⚠️ Evaluation completed with generation failures. Inspect 'failures' in output JSON.")
        return 1

    print("\n✨ Evaluation complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
