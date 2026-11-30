"""Run the small retrieval and abstention benchmark against the local app."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ask_docs import answer_question
from ollama_client import DEFAULT_EMBEDDING_MODEL
from rag import RetrievalMode


DEFAULT_DATASET = Path(__file__).parent / "evals" / "benchmark.jsonl"
DEFAULT_DOCS = Path(__file__).parent / "sample_documents"


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number} of {path}: {error}") from error
        if not all(key in case for key in ("id", "question", "answerable", "expected_sources")):
            raise ValueError(f"Benchmark case on line {line_number} is missing required fields")
        cases.append(case)
    if not cases:
        raise ValueError(f"No benchmark cases found in {path}")
    return cases


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def run_evaluation(
    dataset: Path,
    docs_dir: Path,
    retrieval: RetrievalMode,
    top_k: int,
    embedding_model: str,
) -> dict[str, Any]:
    cases = load_cases(dataset)
    rows: list[dict[str, Any]] = []
    retrieval_hits = 0
    answerable_count = 0
    answerability_correct = 0
    unsupported_true_positive = 0
    unsupported_false_positive = 0
    unsupported_false_negative = 0

    for case in cases:
        try:
            result = answer_question(
                case["question"],
                docs_dir,
                top_k=top_k,
                retrieval_mode=retrieval,
                embedding_model=embedding_model,
            )
        except RuntimeError as error:
            raise RuntimeError(f"Evaluation case '{case['id']}' failed: {error}") from error
        expected_answerable = bool(case["answerable"])
        predicted_answerable = not result["insufficient_evidence"]
        expected_sources = set(case["expected_sources"])
        expected_sections = set(case.get("expected_sections", []))
        retrieved_sources = {source["file"] for source in result.get("sources", [])}
        retrieved_sections = {source["section"] for source in result.get("sources", [])}
        if expected_answerable:
            if expected_sections:
                retrieval_hit = bool(expected_sections.intersection(retrieved_sections))
            else:
                retrieval_hit = bool(expected_sources.intersection(retrieved_sources))
        else:
            retrieval_hit = None

        if expected_answerable:
            answerable_count += 1
            retrieval_hits += int(retrieval_hit)
        answerability_correct += int(predicted_answerable == expected_answerable)
        if not expected_answerable and not predicted_answerable:
            unsupported_true_positive += 1
        elif expected_answerable and not predicted_answerable:
            unsupported_false_positive += 1
        elif not expected_answerable and predicted_answerable:
            unsupported_false_negative += 1

        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_answerable": expected_answerable,
                "predicted_answerable": predicted_answerable,
                "expected_sources": sorted(expected_sources),
                "expected_sections": sorted(expected_sections),
                "retrieved_sources": sorted(retrieved_sources),
                "retrieved_sections": sorted(retrieved_sections),
                "retrieval_hit_at_k": retrieval_hit,
                "citations": result.get("citations", []),
                "answer": result.get("answer"),
            }
        )

    return {
        "configuration": {
            "retrieval": retrieval,
            "top_k": top_k,
            "embedding_model": embedding_model if retrieval != "keyword" else None,
            "dataset": str(dataset),
            "documents": str(docs_dir),
        },
        "metrics": {
            "cases": len(cases),
            "answerable_retrieval_recall_at_k": _ratio(retrieval_hits, answerable_count),
            "answerability_accuracy": _ratio(answerability_correct, len(cases)),
            "unsupported_precision": _ratio(
                unsupported_true_positive,
                unsupported_true_positive + unsupported_false_positive,
            ),
            "unsupported_recall": _ratio(
                unsupported_true_positive,
                unsupported_true_positive + unsupported_false_negative,
            ),
        },
        "results": rows,
        "metric_notes": [
            "Retrieval recall checks whether an expected section was retrieved for answerable questions when section labels are provided.",
            "Unsupported precision/recall measure the model's insufficient_evidence flag on this small set.",
            "These metrics do not establish factual correctness; inspect answers and citations as well.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--retrieval", choices=["keyword", "semantic", "hybrid"], default="keyword")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--output", type=Path, help="Optional path to save the complete JSON report")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    try:
        report = run_evaluation(
            args.dataset,
            args.docs,
            args.retrieval,
            args.top_k,
            args.embedding_model,
        )
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
