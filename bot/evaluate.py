from __future__ import annotations

import argparse
import json
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

DEFAULT_INPUT = Path("data/evals/questions_for_llm.jsonl")
DEFAULT_OUTPUT = Path("data/evals/questions_for_llm_results.jsonl")
DEFAULT_GEMINI_RPM = 14.0
BASE_SYSTEM_PROMPT = (
    "Jesteś pomocnym asystentem poświęconym wyłącznie serii gier Gothic. "
    "Na pytania spoza Gothic odpowiedz dokładnie: "
    "„Mogę odpowiadać tylko na pytania związane z grą Gothic.” i niczym więcej. "
    "Odpowiadaj po polsku, bez wstępów."
)


class EmbeddingModel(Protocol):
    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = False,
    ) -> Sequence[Sequence[float]]: ...


@dataclass(slots=True)
class RateLimiter:
    """Enforce a minimum interval between consecutive API calls."""

    min_interval_seconds: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _last_call: float | None = None

    def wait(self) -> None:
        """Sleep if needed so calls stay within the configured rate limit."""
        if self.min_interval_seconds <= 0:
            return
        now = self.clock()
        if self._last_call is not None:
            remaining = self.min_interval_seconds - (now - self._last_call)
            if remaining > 0:
                self.sleep(remaining)
                now = self.clock()
        self._last_call = now


@dataclass(slots=True)
class EvaluationQuestion:
    source: dict[str, object]
    question: str
    expected_answer: str
    must_contain: list[str]


def normalize_for_matching(text: str) -> str:
    """Normalize case and Polish diacritics before substring matching."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def matches_must_contain(answer: str, must_contain: list[str]) -> bool:
    """Require every entry, allowing pipe-separated alternatives per entry."""
    normalized_answer = normalize_for_matching(answer)
    for requirement in must_contain:
        alternatives = [
            normalize_for_matching(alternative.strip())
            for alternative in requirement.split("|")
            if alternative.strip()
        ]
        if not alternatives or not any(
            alternative in normalized_answer for alternative in alternatives
        ):
            return False
    return True


def cosine_similarities(
    answers: list[str],
    expected_answer: str,
    embedding_model: EmbeddingModel,
) -> list[float]:
    """Compare answers to the expected answer using normalized embeddings."""
    embeddings = embedding_model.encode(
        [*answers, expected_answer],
        normalize_embeddings=True,
    )
    expected_vector = embeddings[-1]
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
        for answer_vector in embeddings[:-1]
    ]


def load_questions(input_path: Path) -> list[EvaluationQuestion]:
    """Load and validate JSONL questions, skipping empty question records."""
    questions: list[EvaluationQuestion] = []
    with input_path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{input_path}:{line_number}: invalid JSON: {error.msg}"
                ) from error

            if not isinstance(record, dict):
                raise TypeError(
                    f"{input_path}:{line_number}: each record must be a JSON object"
                )

            question = record.get("question")
            if not isinstance(question, str):
                raise TypeError(
                    f"{input_path}:{line_number}: 'question' must be a string"
                )
            if not question.strip():
                continue

            expected_answer = record.get("expected_answer")
            if not isinstance(expected_answer, str):
                raise TypeError(
                    f"{input_path}:{line_number}: 'expected_answer' must be a string"
                )

            must_contain = record.get("must_contain")
            if not isinstance(must_contain, list) or not all(
                isinstance(item, str) for item in must_contain
            ):
                raise TypeError(
                    f"{input_path}:{line_number}: "
                    "'must_contain' must be a list of strings"
                )

            questions.append(
                EvaluationQuestion(
                    source=record,
                    question=question,
                    expected_answer=expected_answer,
                    must_contain=must_contain,
                )
            )
    return questions


def evaluate_questions(
    questions: list[EvaluationQuestion],
    generate_answer: Callable[[list[dict[str, str]]], str],
    build_rag_prompt: Callable[[str, str], str],
    retrieve_context: Callable[[str], str],
    retrieve_context_with_reranker: Callable[[str], str],
    embedding_model: EmbeddingModel,
) -> list[dict[str, object]]:
    """Evaluate every question without retrieval, with retrieval, and with reranking."""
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

    retrieval_answers: list[str] = []
    for index, item in enumerate(questions, start=1):
        print(f"[Z retrievalem] {index}/{len(questions)}")
        context = retrieve_context(item.question)
        retrieval_answers.append(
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

    reranker_answers: list[str] = []
    for index, item in enumerate(questions, start=1):
        print(f"[Z retrievalem + reranker] {index}/{len(questions)}")
        context = retrieve_context_with_reranker(item.question)
        reranker_answers.append(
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
    for item, baseline_answer, retrieval_answer, reranker_answer in zip(
        questions,
        baseline_answers,
        retrieval_answers,
        reranker_answers,
        strict=True,
    ):
        baseline_similarity, retrieval_similarity, reranker_similarity = (
            cosine_similarities(
                [baseline_answer, retrieval_answer, reranker_answer],
                item.expected_answer,
                embedding_model,
            )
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
                "answer_with_rag": retrieval_answer,
                "similarity_with_rag": retrieval_similarity,
                "satisfactory_with_rag": matches_must_contain(
                    retrieval_answer,
                    item.must_contain,
                ),
                "answer_with_rag_reranker": reranker_answer,
                "similarity_with_rag_reranker": reranker_similarity,
                "satisfactory_with_rag_reranker": matches_must_contain(
                    reranker_answer,
                    item.must_contain,
                ),
            }
        )
    return results


def main() -> None:
    """Run the evaluator for the selected local or Gemini model."""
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
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.rpm is not None and args.rpm < 0:
        parser.error("--rpm must be >= 0.")

    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output paths must be different.")

    questions = load_questions(args.input)
    if not questions:
        parser.error(f"No non-empty questions found in {args.input}.")

    from chat_with_retrieval import (
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        QDRANT_URL,
        RERANKER_MODEL,
        build_user_prompt,
        get_device,
    )
    from chat_with_retrieval import (
        retrieve_context as retrieve_with_context,
    )
    from chat_with_retrieval import (
        retrieve_context_with_reranker as retrieve_with_reranker,
    )
    from qdrant_client import QdrantClient
    from sentence_transformers import CrossEncoder, SentenceTransformer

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
    print(f"Qdrant: {QDRANT_URL}, collection: {COLLECTION_NAME}")
    qdrant = QdrantClient(url=QDRANT_URL)
    try:
        device = get_device()
        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=device,
        )
        reranker_model = CrossEncoder(
            RERANKER_MODEL,
            device=device,
        )
        results = evaluate_questions(
            questions,
            generate_answer,
            build_user_prompt,
            lambda question: retrieve_with_context(
                question,
                qdrant,
                embedding_model,
            ),
            lambda question: retrieve_with_reranker(
                question,
                qdrant,
                embedding_model,
                reranker_model,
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
