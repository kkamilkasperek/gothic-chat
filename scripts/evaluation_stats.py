import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class EvaluationStats:
    average_similarity: float
    correct_answers: int
    total_questions: int


def load_results(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as results_file:
        for line_number, line in enumerate(results_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise TypeError(
                    f"{path}:{line_number}: each record must be a JSON object"
                )
            records.append(record)
    return records


def calculate_stats(
    records: list[dict[str, object]],
    similarity_key: str,
    satisfactory_key: str,
) -> EvaluationStats:
    if not records:
        raise ValueError("The results file contains no records.")

    similarities: list[float] = []
    correct_answers = 0
    for record_number, record in enumerate(records, start=1):
        similarity = record.get(similarity_key)
        if (
            not isinstance(similarity, int | float)
            or isinstance(similarity, bool)
            or not math.isfinite(similarity)
        ):
            raise TypeError(
                f"Record {record_number}: '{similarity_key}' must be a finite number."
            )
        satisfactory = record.get(satisfactory_key)
        if not isinstance(satisfactory, bool):
            raise TypeError(
                f"Record {record_number}: '{satisfactory_key}' must be a boolean."
            )

        similarities.append(float(similarity))
        correct_answers += satisfactory

    return EvaluationStats(
        average_similarity=sum(similarities) / len(similarities),
        correct_answers=correct_answers,
        total_questions=len(records),
    )


def print_stats(label: str, stats: EvaluationStats) -> None:
    percentage = stats.correct_answers / stats.total_questions * 100
    print(f"{label}:")
    print(f"  Średnie podobieństwo: {stats.average_similarity:.4f}")
    print(
        "  Poprawne odpowiedzi: "
        f"{stats.correct_answers}/{stats.total_questions} ({percentage:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "results_file",
        type=Path,
        help="Path to the evaluation results JSONL file.",
    )
    args = parser.parse_args()

    records = load_results(args.results_file)
    print(f"Statystyki ewaluacji ({len(records)} pytań)\n")
    print_stats(
        "Bez RAG",
        calculate_stats(
            records,
            "similarity_without_rag",
            "satisfactory_without_rag",
        ),
    )
    print()
    print_stats(
        "Z RAG",
        calculate_stats(
            records,
            "similarity_with_rag",
            "satisfactory_with_rag",
        ),
    )
    if "similarity_with_rag_reranker" in records[0]:
        print()
        print_stats(
            "Z RAG + reranker",
            calculate_stats(
                records,
                "similarity_with_rag_reranker",
                "satisfactory_with_rag_reranker",
            ),
        )


if __name__ == "__main__":
    main()
