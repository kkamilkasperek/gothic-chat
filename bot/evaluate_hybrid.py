from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evaluate import (
    BASE_SYSTEM_PROMPT,
    DEFAULT_GEMINI_RPM,
    EvaluationQuestion,
    RateLimiter,
    load_questions,
    matches_must_contain,
)

DEFAULT_OUTPUT = Path("data/evals/questions_for_llm_hybrid_results.jsonl")


def cosine_similarities(
    answers: list[str],
    expected_answer: str,
    embedding_model: Any,
) -> list[float]:
    """Compare answers using the dense output from the BGE-M3 model."""
    embeddings: dict[str, Any] = embedding_model.encode(
        [*answers, expected_answer],
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    dense_vectors = embeddings["dense_vecs"]
    expected_vector = dense_vectors[-1]
    return [
        float(
            sum(
                float(value) * float(expected_value)
                for value, expected_value in zip(
                    answer_vector,
                    expected_vector,
                    strict=True,
                )
            )
        )
        for answer_vector in dense_vectors[:-1]
    ]


def evaluate_hybrid_questions(
    questions: list[EvaluationQuestion],
    generate_answer: Callable[[list[dict[str, str]]], str],
    build_rag_prompt: Callable[[str, str], str],
    retrieve_context: Callable[[str], str],
    embedding_model: Any,
) -> list[dict[str, object]]:
    """Evaluate every question without RAG and with dense+sparse RAG."""
    baseline_answers: list[str] = []
    for index, item in enumerate(questions, start=1):
        print(f"[Bez RAG] {index}/{len(questions)}")
        baseline_answers.append(
            generate_answer(
                [
                    {"role": "system", "content": BASE_SYSTEM_PROMPT},
                    {"role": "user", "content": item.question},
                ]
            )
        )

    hybrid_answers: list[str] = []
    for index, item in enumerate(questions, start=1):
        print(f"[RAG dense + sparse] {index}/{len(questions)}")
        context = retrieve_context(item.question)
        hybrid_answers.append(
            generate_answer(
                [
                    {"role": "system", "content": BASE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_rag_prompt(item.question, context),
                    },
                ]
            )
        )

    results: list[dict[str, object]] = []
    for item, baseline_answer, hybrid_answer in zip(
        questions,
        baseline_answers,
        hybrid_answers,
        strict=True,
    ):
        baseline_similarity, hybrid_similarity = cosine_similarities(
            [baseline_answer, hybrid_answer],
            item.expected_answer,
            embedding_model,
        )
        results.append(
            {
                **item.source,
                "answer_without_rag": baseline_answer,
                "similarity_without_rag": baseline_similarity,
                "satisfactory_without_rag": matches_must_contain(
                    baseline_answer,
                    item.must_contain,
                ),
                "answer_with_rag": hybrid_answer,
                "similarity_with_rag": hybrid_similarity,
                "satisfactory_with_rag": matches_must_contain(
                    hybrid_answer,
                    item.must_contain,
                ),
            }
        )
    return results


def main() -> None:
    """Run the evaluator for dense+sparse retrieval with a local or Gemini model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=("local", "gemini"),
        required=True,
        help="Model backend: local Ollama or Gemini API.",
    )
    parser.add_argument("--model", help="Model name; defaults to the bot's model.")
    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help=(
            "Max requests per minute (defaults to 14 for gemini Free Tier, "
            "0 to disable; disabled by default for local)."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/evals/questions_for_llm.jsonl"),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.rpm is not None and args.rpm < 0:
        parser.error("--rpm must be >= 0.")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output paths must be different.")

    questions = load_questions(args.input)
    if not questions:
        parser.error(f"No non-empty questions found in {args.input}.")

    from FlagEmbedding import BGEM3FlagModel
    from qdrant_client import QdrantClient

    from chat_with_retrieval import (
        HYBRID_COLLECTION_NAME,
        QDRANT_URL,
        build_user_prompt,
        get_device,
        retrieve_context_dense_sparse,
    )

    effective_rpm = (
        args.rpm
        if args.rpm is not None
        else (DEFAULT_GEMINI_RPM if args.provider == "gemini" else 0.0)
    )
    rate_limiter = (
        RateLimiter(60.0 / effective_rpm) if effective_rpm > 0 else None
    )

    if args.provider == "local":
        from chat_with_retrieval import LLM_MODEL
        from chat_with_retrieval import generate_answer as ollama_answer

        model_name = args.model or LLM_MODEL

        def generate_answer(messages: list[dict[str, str]]) -> str:
            if rate_limiter is not None:
                rate_limiter.wait()
            return ollama_answer(messages, model=model_name)

    else:
        from chat_with_retrieval_gemini import (
            GEMINI_MODEL,
            TEMPORARY_ERROR_MESSAGE,
        )
        from chat_with_retrieval_gemini import (
            generate_answer as gemini_answer,
        )

        model_name = args.model or GEMINI_MODEL

        def log_rate_limit_wait(delay: float, attempt: int, limit: int) -> None:
            print(
                f"Limit API (429), czekam {delay:.1f}s (próba {attempt}/{limit})...",
                flush=True,
            )

        def generate_answer(messages: list[dict[str, str]]) -> str:
            if rate_limiter is not None:
                rate_limiter.wait()
            answer = gemini_answer(
                messages,
                model=model_name,
                on_rate_limit_wait=log_rate_limit_wait,
            )
            if answer == TEMPORARY_ERROR_MESSAGE:
                raise RuntimeError(
                    "Gemini did not return an answer after retrying; "
                    "the evaluation was stopped."
                )
            return answer

    print(f"Provider: {args.provider}, model: {model_name}")
    if rate_limiter is not None:
        print(
            f"Rate limit: {effective_rpm:g} RPM "
            f"(min. odstęp {rate_limiter.min_interval_seconds:.2f}s)"
        )
    print(f"Qdrant: {QDRANT_URL}, collection: {HYBRID_COLLECTION_NAME}")

    qdrant = QdrantClient(url=QDRANT_URL)
    try:
        embedding_model = BGEM3FlagModel(
            "BAAI/bge-m3",
            devices=get_device(),
            normalize_embeddings=True,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        results = evaluate_hybrid_questions(
            questions,
            generate_answer,
            build_user_prompt,
            lambda question: retrieve_context_dense_sparse(
                question,
                qdrant,
                embedding_model,
            ),
            embedding_model,
        )
    finally:
        qdrant.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for result in results:
            output_file.write(
                json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
            )
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
